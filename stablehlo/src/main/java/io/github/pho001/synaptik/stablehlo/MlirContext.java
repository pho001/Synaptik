package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.IdentityHashMap;
import java.util.StringJoiner;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Supplier;

/** One emission scope. SSA names are unique across its nested regions. */
final class MlirContext {
    final boolean nativeFft;

    MlirContext() { this(false); }
    MlirContext(boolean nativeFft) { this.nativeFft = nativeFft; }

    private final StringBuilder text = new StringBuilder();
    private int indentation;
    private int nextValue;
    private final LinkedHashMap<String, Integer> errorCodes = new LinkedHashMap<>();
    private final IdentityHashMap<Value, Value> activity = new IdentityHashMap<>();
    private final IdentityHashMap<Value, Integer> uniqueIndexAxes = new IdentityHashMap<>();
    private IdentityHashMap<Value, Value> explicitBroadcasts;
    private IdentityHashMap<Value, SelectedColumn> selectedColumns;
    private IdentityHashMap<Value, ScalarValue> splats;
    private Value status;
    final IdentityHashMap<GraphOperation.Scan, ScanRows.Proof> scanRows = new IdentityHashMap<>();

    /** Internal integers have no invented frontend dtype/descriptor. */
    static final class Value {
        private final String name;
        private final String elementType;
        private final Shape shape;
        private final TensorDescriptor descriptor;

        private Value(String name, String elementType, Shape shape, TensorDescriptor descriptor) {
            this.name = name;
            this.elementType = elementType;
            this.shape = shape;
            this.descriptor = descriptor;
        }

        String name() { return name; }
        String elementType() { return elementType; }
        Shape shape() { return shape; }
        TensorDescriptor descriptor() {
            if (descriptor == null) {
                throw new IllegalStateException("Internal MLIR type has no tensor descriptor: " + elementType);
            }
            return descriptor;
        }
        DataType dataType() { return descriptor().dataType(); }
    }

    Value fresh(TensorDescriptor descriptor) {
        return new Value("%v" + nextValue++, elementType(descriptor.dataType()),
                descriptor.shape(), descriptor);
    }

    Value freshRaw(String element, Shape shape) {
        DataType logical = switch (element) {
            case "f64" -> DataType.FLOAT64;
            case "f32" -> DataType.FLOAT32;
            case "bf16" -> DataType.BFLOAT16;
            case "f16" -> DataType.FLOAT16;
            case "f8E4M3FN" -> DataType.FLOAT8_E4M3;
            case "f8E5M2" -> DataType.FLOAT8_E5M2;
            case "i32" -> DataType.INT32;
            case "i64" -> DataType.INT64;
            case "i1" -> DataType.BOOL;
            default -> null;
        };
        return new Value("%v" + nextValue++, element, shape,
                logical == null ? null : new TensorDescriptor(logical, shape));
    }

    private Value freshLike(Value value) {
        Value result = value.descriptor == null ? freshRaw(value.elementType(), value.shape())
                : fresh(value.descriptor);
        Value mask = activity.get(value);
        if (mask != null) activity.put(result, mask);
        return result;
    }

    List<Value> freshAll(List<TensorDescriptor> descriptors) {
        var values = new ArrayList<Value>(descriptors.size());
        for (TensorDescriptor descriptor : descriptors) values.add(fresh(descriptor));
        return values;
    }

    /** Exact emitted ordering outputs only; arbitrary tensor transformations do not inherit this proof. */
    void recordUniqueIndices(Value value, int axis) {
        uniqueIndexAxes.put(value, axis);
    }

    boolean hasUniqueIndices(Value value, int axis) {
        return Integer.valueOf(axis).equals(uniqueIndexAxes.get(value));
    }

    record SelectedColumn(Value matrix, long index) {}

    void recordSelectedColumn(Value column, Value matrix, long index) {
        if (selectedColumns == null) selectedColumns = new IdentityHashMap<>();
        selectedColumns.put(column, new SelectedColumn(matrix, index));
    }

    SelectedColumn selectedColumn(Value column) {
        return selectedColumns == null ? null : selectedColumns.get(column);
    }

    List<Value> emit(String operation, List<Value> inputs, List<TensorDescriptor> outputs,
                     String attributes) {
        List<Value> results = freshAll(outputs);
        emitInto(operation, inputs, results, attributes);
        return results;
    }

    void emitInto(String operation, List<Value> inputs, List<Value> outputs, String attributes) {
        line(assignment(outputs) + "\"stablehlo." + operation + "\"(" + names(inputs) + ")"
                + (attributes.isEmpty() ? "" : " {" + attributes + "}")
                + " : " + types(inputs) + " -> " + types(outputs));
        propagateActivity(operation, inputs, outputs, attributes);
    }

    Value one(String operation, List<Value> inputs, TensorDescriptor output, String attributes) {
        Value result = fresh(output);
        emitInto(operation, inputs, List.of(result), attributes);
        return result;
    }

    Value oneRaw(String operation, List<Value> inputs, String element, Shape shape, String attributes) {
        Value result = freshRaw(element, shape);
        emitInto(operation, inputs, List.of(result), attributes);
        return result;
    }

    void line(String line) {
        text.repeat(' ', indentation * 2).append(line).append('\n');
    }

    void indent() { indentation++; }
    void dedent() {
        if (indentation == 0) throw new IllegalStateException("Unbalanced MLIR indentation");
        indentation--;
    }
    String contents() { return text.toString(); }

    String type(Value value) { return type(value.elementType(), value.shape()); }
    String type(TensorDescriptor descriptor) { return type(elementType(descriptor.dataType()), descriptor.shape()); }

    private String type(String element, Shape shape) {
        var result = new StringBuilder("tensor<");
        for (int axis = 0; axis < shape.rank(); axis++) result.append(dim(shape, axis)).append('x');
        return result.append(element).append('>').toString();
    }

    String types(List<Value> values) {
        var result = new StringJoiner(", ", "(", ")");
        for (Value value : values) result.add(type(value));
        return result.toString();
    }

    String typesFor(List<TensorDescriptor> descriptors) {
        var result = new StringJoiner(", ", "(", ")");
        for (TensorDescriptor descriptor : descriptors) result.add(type(descriptor));
        return result.toString();
    }

    String names(List<Value> values) {
        var result = new StringJoiner(", ");
        for (Value value : values) result.add(value.name());
        return result.toString();
    }

    String bindings(List<Value> values) {
        var result = new StringJoiner(", ");
        for (Value value : values) result.add(value.name() + ": " + type(value));
        return result.toString();
    }

    private String assignment(List<Value> values) { return values.isEmpty() ? "" : names(values) + " = "; }

    void returnValues(List<Value> values) {
        line("\"stablehlo.return\"(" + names(values) + ") : " + types(values) + " -> ()");
    }

    static String elementType(DataType type) {
        return switch (type) {
            case FLOAT64 -> "f64";
            case FLOAT32 -> "f32";
            case BFLOAT16 -> "bf16";
            case FLOAT16 -> "f16";
            case FLOAT8_E4M3 -> "f8E4M3FN";
            case FLOAT8_E5M2 -> "f8E5M2";
            case INT32 -> "i32";
            case INT64 -> "i64";
            case BOOL -> "i1";
        };
    }

    static String i64Array(List<? extends Number> values) {
        if (values.isEmpty()) return "array<i64>";
        var result = new StringJoiner(", ", "array<i64: ", ">");
        for (Number value : values) result.add(Long.toString(value.longValue()));
        return result.toString();
    }

    static String i64Array(long[] values) {
        if (values.length == 0) return "array<i64>";
        var result = new StringJoiner(", ", "array<i64: ", ">");
        for (long value : values) result.add(Long.toString(value));
        return result.toString();
    }

    static long dim(Shape shape, int axis) { return ((StaticDimension) shape.dimension(axis)).size(); }
    static long[] dims(Shape shape) { return shape.toLongArray(); }

    Value constant(ScalarValue scalar, Shape shape) {
        var descriptor = new TensorDescriptor(scalar.dataType(), shape);
        String literal = switch (scalar.dataType()) {
            case FLOAT64 -> "0x" + HexFormat.of().toHexDigits(Double.doubleToRawLongBits(scalar.float64Value()));
            case FLOAT32 -> "0x" + HexFormat.of().toHexDigits(Float.floatToRawIntBits(scalar.float32Value()));
            case BFLOAT16 -> "0x" + HexFormat.of().toHexDigits(scalar.bfloat16Bits());
            case FLOAT16 -> "0x" + HexFormat.of().toHexDigits(scalar.float16Bits());
            case FLOAT8_E4M3 -> "0x" + HexFormat.of().toHexDigits(scalar.float8E4m3Bits());
            case FLOAT8_E5M2 -> "0x" + HexFormat.of().toHexDigits(scalar.float8E5m2Bits());
            case INT32 -> Integer.toString(scalar.int32Value());
            case INT64 -> Long.toString(scalar.int64Value());
            case BOOL -> Boolean.toString(scalar.booleanValue());
        };
        String dense = shape.elementCount() == 0 ? "dense<>" : "dense<" + literal + ">";
        return one("constant", List.of(), descriptor, "value = " + dense + " : " + type(descriptor));
    }

    Value full(ScalarValue scalar, Shape shape) {
        var result = constant(scalar, shape);
        if (shape.rank() > 0 && (scalar.dataType().isFloating()
                || scalar.dataType() == DataType.INT64 && shape.rank() == 1) && shape.elementCount() > 0) {
            if (splats == null) splats = new IdentityHashMap<>();
            splats.put(result, scalar);
        }
        return result;
    }

    ScalarValue splat(Value value) {
        return splats == null || activity.containsKey(value) ? null : splats.get(value);
    }

    ScalarValue floatingSplat(Value value) {
        var scalar = splat(value);
        return scalar != null && scalar.dataType().isFloating() ? scalar : null;
    }

    Value scalar(ScalarValue value) { return constant(value, Shape.scalar()); }
    Value integer(long value) { return scalar(ScalarValue.int64(value)); }
    Value bool(boolean value) { return scalar(ScalarValue.bool(value)); }
    Value zero(DataType type, Shape shape) { return constant(ScalarValue.zero(type), shape); }
    Value one(DataType type, Shape shape) { return constant(ScalarValue.one(type), shape); }

    Value number(DataType type, double value, Shape shape) {
        ScalarValue scalar = switch (type) {
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32 -> ScalarValue.float32((float) value);
            case BFLOAT16 -> ScalarValue.bfloat16((float) value);
            case FLOAT16 -> ScalarValue.float16((float) value);
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3((float) value);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2((float) value);
            case INT32 -> ScalarValue.int32((int) value);
            case INT64 -> ScalarValue.int64((long) value);
            case BOOL -> ScalarValue.bool(value != 0);
        };
        return constant(scalar, shape);
    }

    Value convert(Value value, DataType target) { return convertRaw(value, elementType(target)); }
    Value convertRaw(Value value, String target) {
        if (value.elementType().equals(target)) return value;
        return oneRaw("convert", List.of(value), target, value.shape(), "");
    }

    /** Optional wider work type for stable statistics/approximations, not a global compute policy. */
    static DataType workType(DataType type) { return type.isFloating() && type != DataType.FLOAT64 ? DataType.FLOAT32 : type; }
    Value work(Value value) { return convert(value, workType(value.dataType())); }

    Value finish(Value value, TensorDescriptor output) {
        if (!value.shape().equals(output.shape())) {
            throw new IllegalArgumentException("Lowered shape " + value.shape() + " differs from " + output.shape());
        }
        return NumericLowering.cast(this, value, output.dataType());
    }

    Value reshape(Value value, Shape target) {
        if (value.shape().equals(target)) return value;
        if (value.shape().elementCount() != target.elementCount()) {
            throw new IllegalArgumentException("Reshape changes element count");
        }
        return oneRaw("reshape", List.of(value), value.elementType(), target, "");
    }

    Value explicitBroadcast(Value value, Shape target) {
        var result = broadcast(value, target);
        if (result != value) {
            if (explicitBroadcasts == null) explicitBroadcasts = new IdentityHashMap<>();
            explicitBroadcasts.put(result, value);
        }
        return result;
    }

    Value broadcastSource(Value value) {
        if (explicitBroadcasts == null || activity.containsKey(value)) return null;
        var source = explicitBroadcasts.get(value);
        return activity.containsKey(source) ? null : source;
    }

    Value broadcast(Value value, Shape target) {
        if (value.shape().equals(target)) return value;
        int offset = target.rank() - value.shape().rank();
        if (offset < 0) throw new IllegalArgumentException("Broadcast reduces rank");
        var axes = new ArrayList<Integer>(value.shape().rank());
        for (int axis = 0; axis < value.shape().rank(); axis++) axes.add(axis + offset);
        return broadcast(value, target, axes);
    }

    Value broadcast(Value value, Shape target, List<Integer> axes) {
        if (axes.size() != value.shape().rank()) throw new IllegalArgumentException("Broadcast rank mismatch");
        boolean[] seen = new boolean[target.rank()];
        for (int axis = 0; axis < axes.size(); axis++) {
            int targetAxis = axes.get(axis);
            if (targetAxis < 0 || targetAxis >= seen.length || seen[targetAxis]) {
                throw new IllegalArgumentException("Invalid broadcast dimensions");
            }
            seen[targetAxis] = true;
            long sourceSize = dim(value.shape(), axis);
            if (sourceSize != 1 && sourceSize != dim(target, targetAxis)) {
                throw new IllegalArgumentException("Incompatible concrete broadcast");
            }
        }
        return oneRaw("broadcast_in_dim", List.of(value), value.elementType(), target,
                "broadcast_dimensions = " + i64Array(axes));
    }

    private Shape broadcastShape(Shape left, Shape right) {
        int rank = Math.max(left.rank(), right.rank());
        long[] sizes = new long[rank];
        for (int axis = 0; axis < rank; axis++) {
            int leftAxis = axis - rank + left.rank();
            int rightAxis = axis - rank + right.rank();
            long a = leftAxis < 0 ? 1 : dim(left, leftAxis);
            long b = rightAxis < 0 ? 1 : dim(right, rightAxis);
            if (a != b && a != 1 && b != 1) throw new IllegalArgumentException("Incompatible broadcast dimensions");
            sizes[axis] = a == 1 ? b : a;
        }
        return Shape.of(sizes);
    }

    Value transpose(Value value, List<Integer> permutation) {
        int rank = value.shape().rank();
        if (permutation.size() != rank) throw new IllegalArgumentException("Transpose rank mismatch");
        long[] sizes = new long[rank];
        long[] axes = new long[rank];
        boolean[] seen = new boolean[rank];
        for (int axis = 0; axis < rank; axis++) {
            int source = value.shape().normalizeAxis(permutation.get(axis));
            if (seen[source]) throw new IllegalArgumentException("Repeated transpose axis");
            seen[source] = true;
            axes[axis] = source;
            sizes[axis] = dim(value.shape(), source);
        }
        return oneRaw("transpose", List.of(value), value.elementType(), Shape.of(sizes),
                "permutation = " + i64Array(axes));
    }

    Value reverse(Value value, List<Integer> axes) {
        if (axes.isEmpty()) return value;
        return oneRaw("reverse", List.of(value), value.elementType(), value.shape(),
                "dimensions = " + i64Array(axes));
    }

    Value unary(String operation, Value input) {
        return oneRaw(operation, List.of(input), input.elementType(), input.shape(), "");
    }

    Value binary(String operation, Value left, Value right) {
        requireSameElements(left, right);
        Shape target = broadcastShape(left.shape(), right.shape());
        return oneRaw(operation, List.of(broadcast(left, target), broadcast(right, target)),
                left.elementType(), target, "");
    }

    Value binary(String operation, Value left, Value right, TensorDescriptor target) {
        return one(operation, List.of(broadcast(convert(left, target.dataType()), target.shape()),
                        broadcast(convert(right, target.dataType()), target.shape())), target, "");
    }

    Value compare(String direction, Value left, Value right) {
        requireSameElements(left, right);
        Shape target = broadcastShape(left.shape(), right.shape());
        String element = left.elementType();
        String comparison = element.startsWith("f") || element.equals("bf16") ? "FLOAT"
                : element.startsWith("ui") || element.equals("i1") ? "UNSIGNED" : "SIGNED";
        return one("compare", List.of(broadcast(left, target), broadcast(right, target)),
                new TensorDescriptor(DataType.BOOL, target),
                "comparison_direction = #stablehlo<comparison_direction " + direction
                        + ">, compare_type = #stablehlo<comparison_type " + comparison + ">");
    }

    Value select(Value predicate, Value whenTrue, Value whenFalse) {
        if (!predicate.elementType().equals("i1")) throw new IllegalArgumentException("Select requires a predicate");
        requireSameElements(whenTrue, whenFalse);
        Shape target = broadcastShape(broadcastShape(whenTrue.shape(), whenFalse.shape()), predicate.shape());
        return oneRaw("select", List.of(broadcast(predicate, target), broadcast(whenTrue, target),
                broadcast(whenFalse, target)), whenTrue.elementType(), target, "");
    }

    Value reduce(Value input, List<Integer> axes, String operation, ScalarValue initial) {
        if (axes.isEmpty()) return input;
        if (!input.elementType().equals(elementType(initial.dataType()))) {
            throw new IllegalArgumentException("Reduction initializer type mismatch");
        }
        boolean[] reduced = new boolean[input.shape().rank()];
        for (int axis : axes) {
            if (axis < 0 || axis >= reduced.length || reduced[axis]) throw new IllegalArgumentException("Invalid reduction axis");
            reduced[axis] = true;
        }
        long[] sizes = new long[input.shape().rank() - axes.size()];
        int next = 0;
        for (int axis = 0; axis < reduced.length; axis++) if (!reduced[axis]) sizes[next++] = dim(input.shape(), axis);
        Value seed = scalar(initial);
        Value output = freshRaw(input.elementType(), Shape.of(sizes));
        List<Value> operands = List.of(input, seed);
        line(output.name() + " = \"stablehlo.reduce\"(" + names(operands) + ") ({");
        indent();
        Value left = freshRaw(input.elementType(), Shape.scalar());
        Value right = freshRaw(input.elementType(), Shape.scalar());
        line("^bb0(" + bindings(List.of(left, right)) + "):");
        indent();
        returnValues(List.of(binary(operation, left, right)));
        dedent();
        dedent();
        line("}) {dimensions = " + i64Array(axes) + "} : " + types(operands) + " -> " + types(List.of(output)));
        return output;
    }

    Value slice(Value input, long[] starts, long[] limits, long[] strides) {
        int rank = input.shape().rank();
        if (starts.length != rank || limits.length != rank || strides.length != rank) {
            throw new IllegalArgumentException("Slice rank mismatch");
        }
        long[] sizes = new long[rank];
        for (int axis = 0; axis < rank; axis++) {
            if (starts[axis] < 0 || limits[axis] < starts[axis] || limits[axis] > dim(input.shape(), axis)
                    || strides[axis] < 1) throw new IllegalArgumentException("Invalid concrete slice");
            long distance = limits[axis] - starts[axis];
            sizes[axis] = distance == 0 ? 0 : 1 + (distance - 1) / strides[axis];
        }
        return oneRaw("slice", List.of(input), input.elementType(), Shape.of(sizes),
                "start_indices = " + i64Array(starts) + ", limit_indices = " + i64Array(limits)
                        + ", strides = " + i64Array(strides));
    }

    Value dynamicSlice(Value input, List<Value> starts, long[] sizes) {
        checkStarts(input, starts);
        if (sizes.length != input.shape().rank()) throw new IllegalArgumentException("Dynamic slice rank mismatch");
        for (int axis = 0; axis < sizes.length; axis++) {
            if (sizes[axis] < 0 || sizes[axis] > dim(input.shape(), axis)) {
                throw new IllegalArgumentException("Dynamic slice size is outside the input");
            }
        }
        var operands = new ArrayList<Value>(starts.size() + 1);
        operands.add(input);
        operands.addAll(starts);
        return oneRaw("dynamic_slice", operands, input.elementType(), Shape.of(sizes),
                "slice_sizes = " + i64Array(sizes));
    }

    Value dynamicUpdateSlice(Value input, Value update, List<Value> starts) {
        checkStarts(input, starts);
        requireSameElements(input, update);
        if (update.shape().rank() != input.shape().rank()) throw new IllegalArgumentException("Update rank mismatch");
        for (int axis = 0; axis < input.shape().rank(); axis++) {
            if (dim(update.shape(), axis) > dim(input.shape(), axis)) throw new IllegalArgumentException("Update exceeds input");
        }
        var operands = new ArrayList<Value>(starts.size() + 2);
        operands.add(input);
        operands.add(update);
        operands.addAll(starts);
        return oneRaw("dynamic_update_slice", operands, input.elementType(), input.shape(), "");
    }

    private void checkStarts(Value input, List<Value> starts) {
        if (starts.size() != input.shape().rank()) throw new IllegalArgumentException("Start index rank mismatch");
        String indexType = starts.isEmpty() ? "i64" : starts.getFirst().elementType();
        if (!indexType.equals("i32") && !indexType.equals("i64")) throw new IllegalArgumentException("Non-integral start index");
        for (Value start : starts) {
            if (start.shape().rank() != 0 || !start.elementType().equals(indexType)) {
                throw new IllegalArgumentException("Start indices must be same-type integral scalars");
            }
        }
    }

    Value iota(Shape shape, int axis, DataType type) {
        return one("iota", List.of(), new TensorDescriptor(type, shape), "iota_dimension = " + axis + " : i64");
    }

    Value concatenate(List<Value> inputs, int axis) {
        if (inputs.isEmpty()) throw new IllegalArgumentException("Concatenation requires inputs");
        Value first = inputs.getFirst();
        axis = first.shape().normalizeAxis(axis);
        long[] sizes = dims(first.shape());
        sizes[axis] = 0;
        for (Value input : inputs) {
            requireSameElements(first, input);
            if (input.shape().rank() != sizes.length) throw new IllegalArgumentException("Concatenation rank mismatch");
            for (int dimension = 0; dimension < sizes.length; dimension++) {
                if (dimension != axis && dim(input.shape(), dimension) != sizes[dimension]) {
                    throw new IllegalArgumentException("Concatenation shape mismatch");
                }
            }
            sizes[axis] = Math.addExact(sizes[axis], dim(input.shape(), axis));
        }
        return oneRaw("concatenate", inputs, first.elementType(), Shape.of(sizes), "dimension = " + axis + " : i64");
    }

    Value pad(Value input, long[] low, long[] high, long[] interior, ScalarValue fill) {
        int rank = input.shape().rank();
        if (low.length != rank || high.length != rank || interior.length != rank
                || !input.elementType().equals(elementType(fill.dataType()))) {
            throw new IllegalArgumentException("Padding type/rank mismatch");
        }
        long[] sizes = new long[rank];
        for (int axis = 0; axis < rank; axis++) {
            if (interior[axis] < 0) throw new IllegalArgumentException("Negative interior padding");
            long extent = dim(input.shape(), axis);
            long inner = Math.multiplyExact(Math.max(extent - 1, 0), interior[axis]);
            sizes[axis] = Math.addExact(Math.addExact(Math.addExact(extent, inner), low[axis]), high[axis]);
        }
        return oneRaw("pad", List.of(input, scalar(fill)), input.elementType(), Shape.of(sizes),
                "edge_padding_low = " + i64Array(low) + ", edge_padding_high = " + i64Array(high)
                        + ", interior_padding = " + i64Array(interior));
    }

    Value dotGeneral(Value left, Value right, List<Integer> leftBatch, List<Integer> rightBatch,
                     List<Integer> leftContract, List<Integer> rightContract) {
        return dotGeneral(left, right, leftBatch, rightBatch, leftContract, rightContract, left.elementType());
    }

    Value dotGeneral(Value left, Value right, List<Integer> leftBatch, List<Integer> rightBatch,
                     List<Integer> leftContract, List<Integer> rightContract, String resultElementType) {
        requireSameElements(left, right);
        if (leftBatch.size() != rightBatch.size() || leftContract.size() != rightContract.size()) {
            throw new IllegalArgumentException("Dot dimension count mismatch");
        }
        boolean[] usedLeft = new boolean[left.shape().rank()];
        boolean[] usedRight = new boolean[right.shape().rank()];
        for (int i = 0; i < leftBatch.size(); i++) {
            checkDotAxis(left, right, leftBatch.get(i), rightBatch.get(i), usedLeft, usedRight);
        }
        for (int i = 0; i < leftContract.size(); i++) {
            checkDotAxis(left, right, leftContract.get(i), rightContract.get(i), usedLeft, usedRight);
        }
        long[] sizes = new long[left.shape().rank() + right.shape().rank()
                - leftBatch.size() - 2 * leftContract.size()];
        int next = 0;
        for (int axis : leftBatch) sizes[next++] = dim(left.shape(), axis);
        for (int axis = 0; axis < usedLeft.length; axis++) if (!usedLeft[axis]) sizes[next++] = dim(left.shape(), axis);
        for (int axis = 0; axis < usedRight.length; axis++) if (!usedRight[axis]) sizes[next++] = dim(right.shape(), axis);
        String dimensions = "#stablehlo.dot<lhs_batching_dimensions = " + bracket(leftBatch)
                + ", rhs_batching_dimensions = " + bracket(rightBatch)
                + ", lhs_contracting_dimensions = " + bracket(leftContract)
                + ", rhs_contracting_dimensions = " + bracket(rightContract) + ">";
        return oneRaw("dot_general", List.of(left, right), resultElementType, Shape.of(sizes),
                "dot_dimension_numbers = " + dimensions
                        + ", precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]");
    }

    private void checkDotAxis(Value left, Value right, int a, int b, boolean[] usedLeft, boolean[] usedRight) {
        if (a < 0 || a >= usedLeft.length || b < 0 || b >= usedRight.length || usedLeft[a] || usedRight[b]
                || dim(left.shape(), a) != dim(right.shape(), b)) throw new IllegalArgumentException("Dot dimensions mismatch");
        usedLeft[a] = true;
        usedRight[b] = true;
    }

    private String bracket(List<Integer> axes) {
        var result = new StringJoiner(", ", "[", "]");
        for (int axis : axes) result.add(Integer.toString(axis));
        return result.toString();
    }

    private Value status() {
        if (status == null) status = scalar(ScalarValue.int32(0));
        return status;
    }

    Value finalStatus() { return status(); }
    List<String> runtimeChecks() { return List.copyOf(errorCodes.keySet()); }

    Value isValid() {
        return compare("EQ", status(), scalar(ScalarValue.int32(0)));
    }

    /** Records a checked runtime precondition, ignoring structurally inactive row elements. */
    void require(Value predicate, String message) {
        if (!predicate.elementType().equals("i1")) {
            throw new IllegalArgumentException("A runtime precondition must be Boolean");
        }
        Value mask = activity.get(predicate);
        if (mask != null) predicate = binary("or", unary("not", mask), predicate);
        if (predicate.shape().rank() != 0) {
            var axes = new ArrayList<Integer>(predicate.shape().rank());
            for (int axis = 0; axis < predicate.shape().rank(); axis++) axes.add(axis);
            predicate = reduce(predicate, axes, "and", ScalarValue.bool(true));
        }
        Integer code = errorCodes.get(message);
        if (code == null) {
            code = Math.addExact(errorCodes.size(), 1);
            errorCodes.put(message, code);
        }
        Value firstFailure = binary("and", isValid(), unary("not", predicate));
        status = select(firstFailure, scalar(ScalarValue.int32(code)), status());
        activity.remove(status); // The error channel is global, never a row-valued datum.
    }

    void recordActivity(Value value, Value mask) {
        if (!mask.elementType().equals("i1") || !mask.shape().equals(value.shape())) {
            throw new IllegalArgumentException("Activity mask must match its value's shape");
        }
        activity.put(value, mask);
    }

    Value activityMask(Value value) { return activity.get(value); }

    private void propagateActivity(String operation, List<Value> inputs, List<Value> outputs,
                                   String attributes) {
        if (activity.isEmpty() || inputs.isEmpty() || outputs.size() != 1) return;
        Value output = outputs.getFirst();
        Value sourceMask = activity.get(inputs.getFirst());
        switch (operation) {
            case "reshape", "broadcast_in_dim", "transpose", "reverse", "slice" -> {
                if (sourceMask != null) {
                    Value mask = oneRaw(operation, List.of(sourceMask), "i1", output.shape(), attributes);
                    activity.put(output, mask);
                }
            }
            case "dynamic_slice" -> {
                Value mask = null;
                if (sourceMask != null) {
                    var maskInputs = new ArrayList<Value>(inputs);
                    maskInputs.set(0, sourceMask);
                    mask = oneRaw(operation, maskInputs, "i1", output.shape(), attributes);
                }
                for (int i = 1; i < inputs.size(); i++) {
                    Value indexMask = activity.get(inputs.get(i));
                    if (indexMask != null) {
                        indexMask = broadcast(indexMask, output.shape());
                        mask = mask == null ? indexMask : binary("and", mask, indexMask);
                    }
                }
                if (mask != null) activity.put(output, mask);
            }
            case "dynamic_update_slice" -> {
                if (sourceMask != null) activity.put(output, sourceMask);
            }
            case "convert", "bitcast_convert", "abs", "negate", "add", "subtract",
                    "multiply", "divide", "remainder", "power", "minimum", "maximum",
                    "exponential", "exponential_minus_one", "log", "log_plus_one",
                    "sqrt", "rsqrt", "tanh", "logistic", "sine", "cosine", "sign",
                    "floor", "ceil", "round_nearest_even", "is_finite", "compare",
                    "and", "or", "xor", "not", "shift_left", "shift_right_arithmetic",
                    "shift_right_logical", "count_leading_zeros", "popcnt", "select",
                    "clamp", "cbrt", "atan2" -> {
                Value mask = null;
                for (Value input : inputs) {
                    Value inputMask = activity.get(input);
                    if (inputMask == null) continue;
                    inputMask = broadcast(inputMask, output.shape());
                    if (mask == null) mask = inputMask;
                    else if (mask != inputMask) mask = binary("and", mask, inputMask);
                }
                if (mask != null) activity.put(output, mask);
            }
            default -> { }
        }
    }

    private void appendActivityResults(List<Value> values, List<Value> physical, Value predicateMask) {
        for (Value value : values) {
            Value mask = activity.get(value);
            if (mask == null) mask = one(DataType.BOOL, value.shape());
            if (predicateMask != null) mask = binary("and", mask, broadcast(predicateMask, value.shape()));
            physical.add(mask);
        }
    }


    List<Value> ifThenElse(Value predicate, List<TensorDescriptor> outputs,
                           Supplier<List<Value>> whenTrue, Supplier<List<Value>> whenFalse) {
        return conditional("stablehlo.if", predicate, freshAll(outputs), List.of(whenTrue, whenFalse), true);
    }

    /** Numerical dispatch inside a total primitive; branches must leave checked status untouched. */
    List<Value> pureIfThenElse(Value predicate, List<TensorDescriptor> outputs,
                              Supplier<List<Value>> whenTrue, Supplier<List<Value>> whenFalse) {
        return conditional("stablehlo.if", predicate, freshAll(outputs), List.of(whenTrue, whenFalse), false);
    }

    List<Value> caseOf(Value index, List<TensorDescriptor> outputs, List<Supplier<List<Value>>> branches) {
        if (branches.isEmpty()) throw new IllegalArgumentException("Case requires a branch");
        return conditional("stablehlo.case", index, freshAll(outputs), branches, true);
    }

    private List<Value> conditional(String operation, Value selector, List<Value> results,
                                     List<Supplier<List<Value>>> branches, boolean checked) {
        String element = operation.equals("stablehlo.if") ? "i1" : "i32";
        if (!selector.elementType().equals(element) || selector.shape().rank() != 0) {
            throw new IllegalArgumentException(operation + " requires a scalar " + element + " selector");
        }
        Value incomingStatus = status();
        Value predicateMask = activity.get(selector);
        boolean trackActivity = !activity.isEmpty();
        Value outgoingStatus = checked ? fresh(incomingStatus.descriptor()) : incomingStatus;
        var physicalResults = new ArrayList<Value>(results.size() * (trackActivity ? 2 : 1) + (checked ? 1 : 0));
        physicalResults.addAll(results);
        if (trackActivity) {
            for (Value result : results) physicalResults.add(fresh(new TensorDescriptor(DataType.BOOL, result.shape())));
        }
        if (checked) physicalResults.add(outgoingStatus);
        line(assignment(physicalResults) + "\"" + operation + "\"(" + selector.name() + ") ({");
        for (int branch = 0; branch < branches.size(); branch++) {
            if (branch != 0) line("}, {");
            indent();
            status = incomingStatus;
            List<Value> values = branches.get(branch).get();
            requireTypes(results, values);
            var physical = new ArrayList<Value>(physicalResults.size());
            physical.addAll(values);
            if (trackActivity) appendActivityResults(values, physical, predicateMask);
            if (checked) physical.add(status());
            else if (status != incomingStatus) {
                throw new IllegalArgumentException("A pure conditional branch cannot emit checked control flow");
            }
            returnValues(physical);
            dedent();
        }
        line("}) : " + types(List.of(selector)) + " -> " + types(physicalResults));
        status = outgoingStatus;
        if (trackActivity) {
            for (int i = 0; i < results.size(); i++) activity.put(results.get(i), physicalResults.get(results.size() + i));
        }
        return results;
    }

    List<Value> whileLoop(List<Value> initial, boolean pureCondition, Function<List<Value>, Value> condition,
                          Function<List<Value>, List<Value>> body) {
        int count = initial.size();
        var state = new ArrayList<Value>(count + 2);
        state.addAll(initial);
        if (!pureCondition) state.add(bool(true));
        state.add(status());
        var results = new ArrayList<Value>(state.size());
        var conditionArguments = new ArrayList<Value>(state.size());
        var bodyArguments = new ArrayList<Value>(state.size());
        for (Value value : state) {
            results.add(freshLike(value));
            conditionArguments.add(freshLike(value));
            bodyArguments.add(freshLike(value));
        }
        line(assignment(results) + "\"stablehlo.while\"(" + names(state) + ") ({");
        indent();
        line("^bb0(" + bindings(conditionArguments) + "):");
        indent();
        status = conditionArguments.getLast();
        Value test = pureCondition
                ? condition.apply(conditionArguments.subList(0, count)) : conditionArguments.get(count);
        if (status != conditionArguments.getLast()) throw new IllegalStateException("Pure while condition changed runtime status");
        returnValues(List.of(binary("and", test, isValid())));
        dedent();
        dedent();
        line("}, {");
        indent();
        line("^bb0(" + bindings(bodyArguments) + "):");
        indent();
        status = bodyArguments.getLast();
        List<Value> arguments = bodyArguments.subList(0, count);
        var nextState = new ArrayList<Value>(state.size());
        if (pureCondition) {
            nextState.addAll(body.apply(arguments));
        } else {
            // A checked condition must return its status through the body even on the last test.
            Value runBody = binary("and", condition.apply(arguments), isValid());
            var nextResults = new ArrayList<Value>(count);
            for (Value value : initial) nextResults.add(freshLike(value));
            nextState.addAll(conditional("stablehlo.if", runBody, nextResults,
                    List.of(() -> body.apply(arguments), () -> arguments), true));
            nextState.add(runBody);
        }
        nextState.add(status());
        requireTypes(state, nextState);
        returnValues(nextState);
        dedent();
        dedent();
        line("}) : " + types(state) + " -> " + types(results));
        status = results.getLast();
        return results.subList(0, count);
    }

    /** Fixed, total work leaves any incoming error live outside the loop. */
    List<Value> fixedLoop(long count, List<Value> initial, BiFunction<Value, List<Value>, List<Value>> body) {
        if (count < 0) throw new IllegalArgumentException("Negative iteration count");
        if (count == 0) return initial;
        return countedLoop(integer(count), initial, body, false);
    }

    /** A dynamic or checked body exits at its first recorded failure. */
    List<Value> forLoop(Value limit, List<Value> initial, BiFunction<Value, List<Value>, List<Value>> body) {
        return countedLoop(limit, initial, body, true);
    }

    private List<Value> countedLoop(Value limit, List<Value> initial,
                                    BiFunction<Value, List<Value>, List<Value>> body, boolean checked) {
        if (!limit.elementType().equals("i64") || limit.shape().rank() != 0) {
            throw new IllegalArgumentException("Iteration limit requires a scalar i64");
        }
        Value incomingStatus = status();
        int carryEnd = initial.size() + 1;
        var state = new ArrayList<Value>(carryEnd + (checked ? 1 : 0));
        state.add(integer(0));
        state.addAll(initial);
        if (checked) state.add(incomingStatus);
        var results = new ArrayList<Value>(state.size());
        var conditionArguments = new ArrayList<Value>(state.size());
        var bodyArguments = new ArrayList<Value>(state.size());
        for (Value value : state) {
            results.add(freshLike(value));
            conditionArguments.add(freshLike(value));
            bodyArguments.add(freshLike(value));
        }
        line(assignment(results) + "\"stablehlo.while\"(" + names(state) + ") ({");
        indent();
        line("^bb0(" + bindings(conditionArguments) + "):");
        indent();
        status = checked ? conditionArguments.getLast() : incomingStatus;
        Value predicate = compare("LT", conditionArguments.getFirst(), limit);
        returnValues(List.of(checked ? binary("and", predicate, isValid()) : predicate));
        dedent();
        dedent();
        line("}, {");
        indent();
        line("^bb0(" + bindings(bodyArguments) + "):");
        indent();
        status = checked ? bodyArguments.getLast() : incomingStatus;
        List<Value> next = body.apply(bodyArguments.getFirst(), bodyArguments.subList(1, carryEnd));
        requireTypes(initial, next);
        if (!checked && status != incomingStatus) {
            throw new IllegalArgumentException("A fixed total loop body cannot emit checked control flow");
        }
        var nextState = new ArrayList<Value>(state.size());
        nextState.add(binary("add", bodyArguments.getFirst(), integer(1)));
        nextState.addAll(next);
        if (checked) nextState.add(status());
        returnValues(nextState);
        dedent();
        dedent();
        line("}) : " + types(state) + " -> " + types(results));
        status = checked ? results.getLast() : incomingStatus;
        return results.subList(1, carryEnd);
    }

    private void requireSameElements(Value left, Value right) {
        if (!left.elementType().equals(right.elementType())) {
            throw new IllegalArgumentException("MLIR operand element types differ: "
                    + left.elementType() + " / " + right.elementType());
        }
    }

    private void requireTypes(List<Value> expected, List<Value> actual) {
        if (expected.size() != actual.size()) throw new IllegalArgumentException("Region result count mismatch");
        for (int i = 0; i < expected.size(); i++) {
            if (!expected.get(i).elementType().equals(actual.get(i).elementType())
                    || !expected.get(i).shape().equals(actual.get(i).shape())) {
                throw new IllegalArgumentException("Region result types differ");
            }
        }
    }
}
