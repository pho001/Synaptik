package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.tensor.shape.DimensionExpressions.minimum;

/**
 * Scoped proofs for small integer scalars and vectors derived from a native tensor DAG.
 * Queries return {@code null} when they cannot establish a fact without reading runtime
 * values. Register literal bindings and lexical captures before querying their dependents.
 * This analysis does not execute operators or establish evidence about arbitrary payloads.
 */
public final class ShapeValues {
    private enum Evidence {
        EXACT, GUARDED, NARROWED;

        Evidence and(Evidence other) { return ordinal() >= other.ordinal() ? this : other; }
    }

    private record Extent(long literal, Dimension symbolic, Evidence evidence) {
        Extent(long literal, Dimension symbolic) { this(literal, symbolic, Evidence.EXACT); }
        static Extent of(Dimension dimension) {
            return dimension instanceof StaticDimension fixed ? new Extent(fixed.size(), null) : new Extent(0, dimension);
        }
        Dimension dimension() { return symbolic == null ? new StaticDimension(literal) : symbolic; }
        boolean checked() { return evidence != Evidence.EXACT; }
        Extent requiring(Evidence proof) {
            var combined = evidence.and(proof);
            return combined == evidence ? this : new Extent(literal, symbolic, combined);
        }
    }

    /**
     * A proven scalar. A null symbolic extent denotes a literal; a non-null extent denotes
     * a symbolic expression instead of the literal field.
     * @param literal constant value when {@code symbolic} is null
     * @param symbolic descriptor-derived expression, or null for a literal
     */
    public record IntegerScalar(long literal, Dimension symbolic) {}

    private final Map<Tensor, List<Extent>> known = new IdentityHashMap<>();
    private final Map<Tensor, Tensor> captures = new IdentityHashMap<>();

    /** Starts a new shape-value proof scope. */
    public ShapeValues() {}

    /** Maps a closed region's formal to the already established operand in its enclosing scope. */
    public void capture(Tensor formal, Tensor actual) {
        captures.put(formal, actual);
    }

    /** Whether literals with this descriptor are eligible for bounded shape-value analysis. */
    public static boolean canBind(TensorDescriptor descriptor) {
        var shape = descriptor.shape();
        return !descriptor.hasLogicalFormat() && integer(descriptor.dataType())
                && shape.isFullyStatic() && shape.rank() <= 1 && shape.elementCount() <= 32;
    }

    /** Registers the exact native-order bytes of a small signed integer literal. */
    public void bind(Tensor tensor, byte[] bytes) {
        if (!canBind(tensor.descriptor()) || bytes.length != tensor.descriptor().shape().elementCount()
                * (tensor.descriptor().dataType() == DataType.INT64 ? Long.BYTES : Integer.BYTES))
            throw new IllegalArgumentException("Shape literal must match its small integer descriptor");
        var type = tensor.descriptor().dataType();
        var shape = tensor.descriptor().shape();
        int count = Math.toIntExact(shape.elementCount());
        var data = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        var values = new ArrayList<Extent>(count);
        while (data.hasRemaining()) values.add(new Extent(type == DataType.INT64 ? data.getLong() : data.getInt(), null));
        known.put(tensor, List.copyOf(values));
    }

    /** Returns nonnegative INT64 vector extents, or null without an unconditional proof. */
    public List<Dimension> dimensions(Tensor value) {
        return dimensions(value, false);
    }

    /** Also admits guarded proofs when the caller retains the original runtime validation. */
    public List<Dimension> dimensions(Tensor value, boolean allowChecked) {
        var extents = values(value);
        return extents == null || value.descriptor().dataType() != DataType.INT64
                || value.descriptor().shape().rank() != 1 || extents.stream().anyMatch(e ->
                        e.symbolic() == null && e.literal() < 0 || e.checked() && !allowChecked)
                ? null : extents.stream().map(Extent::dimension).toList();
    }

    /** Whether the inferred value is conditional on retaining its runtime validation. */
    public boolean needsCheck(Tensor value) {
        var extents = values(value);
        return extents != null && extents.stream().anyMatch(Extent::checked);
    }

    /** Reads a checked reshape request; a null entry denotes its single inferred extent marker. */
    public Dimension[] reshapeSizes(Tensor value) {
        var extents = values(value);
        if (extents == null || value.descriptor().dataType() != DataType.INT64
                || value.descriptor().shape().rank() != 1 || extents.stream().anyMatch(Extent::checked)) return null;
        var sizes = new Dimension[extents.size()];
        for (int i = 0; i < sizes.length; i++) {
            var extent = extents.get(i);
            if (extent.symbolic() == null && extent.literal() == -1) continue;
            if (extent.symbolic() == null && extent.literal() < 0)
                throw new IllegalArgumentException("Invalid Reshape extent: " + extent.literal());
            sizes[i] = extent.dimension();
        }
        return sizes;
    }

    /**
     * Refines a runtime reshape descriptor with independently proved axes of a partially known size vector.
     * The caller must still evaluate the original size tensor and validate the entire reshape.
     * Unproved lanes, inferred dimensions, and ambiguous zero-copy markers keep their fallback dimension.
     */
    public Shape refineReshapeShape(Tensor request, Shape source, boolean allowZero, Shape fallback) {
        var descriptor = request.descriptor();
        if (!fallback.isRanked() || !fixedVector(request) || descriptor.dataType() != DataType.INT64
                || descriptor.shape().elementCount() != fallback.rank()) return fallback;
        var pending = new ArrayDeque<Segment>();
        pending.push(new Segment(request, 0));
        Dimension[] refined = null;
        while (!pending.isEmpty()) {
            var segment = pending.pop();
            var value = segment.value();
            var extents = values(value);
            if (extents != null) {
                for (int i = 0; i < extents.size(); i++) {
                    int axis = segment.offset() + i;
                    var dimension = runtimeReshapeAxis(extents.get(i), source, allowZero, axis);
                    if (dimension != null && !dimension.equals(fallback.dimension(axis))) {
                        if (refined == null) refined = fallback.dimensions().toArray(Dimension[]::new);
                        refined[axis] = dimension;
                    }
                }
                continue;
            }
            var actual = captures.get(value);
            if (actual != null) {
                pending.push(new Segment(actual, segment.offset()));
                continue;
            }
            var producer = producerOf(value);
            if (producer != null && producer.operation() instanceof IndexOperation.Concat
                    && producer.inputs().stream().allMatch(ShapeValues::fixedVector)) {
                int offset = segment.offset();
                for (var input : producer.inputs()) {
                    int length = Math.toIntExact(input.descriptor().shape().elementCount());
                    if (length > 0) pending.push(new Segment(input, offset));
                    offset += length;
                }
            }
        }
        return refined == null ? fallback : Shape.ofDimensions(refined);
    }

    private record Segment(Tensor value, int offset) {}

    private static boolean fixedVector(Tensor value) {
        var descriptor = value.descriptor();
        return canBind(descriptor) && descriptor.shape().rank() == 1;
    }

    private static Dimension runtimeReshapeAxis(Extent operand, Shape source, boolean allowZero, int axis) {
        // A successful checked read returns the proved value. A narrowing conversion
        // may return a different value without failing; only a caller with an explicit
        // extent-equality check can use that tentative proof.
        if (operand.evidence() == Evidence.NARROWED) return null;
        var copied = !allowZero && source.isRanked() && axis < source.rank() ? source.dimension(axis) : null;
        if (operand.symbolic() == null) {
            if (operand.literal() < 0) return null;
            if (!allowZero && operand.literal() == 0) return copied;
            return operand.dimension();
        }
        var dimension = operand.symbolic();
        long minimum = minimum(dimension);
        return minimum >= 0 && (allowZero || minimum > 0 || dimension.equals(copied)) ? dimension : null;
    }

    /** Returns the proven integer vector entries, including signed literals. */
    public List<IntegerScalar> integers(Tensor value) {
        var extents = values(value);
        return extents == null || value.descriptor().shape().rank() != 1 || extents.stream().anyMatch(Extent::checked)
                ? null : extents.stream().map(e -> new IntegerScalar(e.literal(), e.symbolic())).toList();
    }

    /** Returns a proven integer scalar, including signed literals. */
    public IntegerScalar scalar(Tensor value) {
        if (!value.descriptor().shape().isRanked() || value.descriptor().shape().rank() != 0) return null;
        var extents = values(value);
        if (extents == null || extents.getFirst().checked()) return null;
        var extent = extents.getFirst();
        return new IntegerScalar(extent.literal(), extent.symbolic());
    }

    /** Returns provably constant integer lanes in logical order, for a scalar or vector. */
    public long[] constants(Tensor value) {
        var extents = values(value);
        return extents == null || extents.stream().anyMatch(e -> e.symbolic() != null || e.checked())
                ? null : extents.stream().mapToLong(Extent::literal).toArray();
    }

    private List<Extent> values(Tensor root) {
        var pending = new ArrayDeque<Tensor>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var value = pending.getLast();
            if (known.containsKey(value)) { pending.removeLast(); continue; }
            var actual = captures.get(value);
            if (actual != null) {
                if (known.containsKey(actual)) known.put(value, known.get(actual));
                else pending.addLast(actual);
                continue;
            }
            var descriptor = value.descriptor();
            if (!canBind(descriptor)) {
                known.put(value, null);
                continue;
            }
            var producer = value.provenance().map(p -> p.producer()).orElse(null);
            if (producer == null || producer.output(0) != value) { known.put(value, null); continue; }
            if (!(producer.operation() instanceof IndexOperation.ShapeOf)) {
                var unknown = producer.inputs().stream().filter(input -> !known.containsKey(input)).findFirst();
                if (unknown.isPresent()) { pending.add(unknown.get()); continue; }
            }
            known.put(value, evaluate(producer));
        }
        return known.get(root);
    }

    private List<Extent> evaluate(TensorProducer producer) {
        var inputs = producer.inputs();
        var descriptor = producer.outputDescriptors().getFirst();
        var type = descriptor.dataType();
        int size = Math.toIntExact(descriptor.shape().elementCount());
        if (producer.operation() instanceof IndexOperation.ShapeOf shape) {
            var source = inputs.getFirst().descriptor().shape();
            return !source.isRanked() ? null : source.dimensions().subList(shape.start(), shape.end())
                    .stream().map(Extent::of).toList();
        }
        if (producer.operation() instanceof Operation.Full full) {
            return java.util.Collections.nCopies(size, literal(type, integer(full.value())));
        }
        if (producer.operation() instanceof IndexOperation.Iota) {
            var result = new ArrayList<Extent>(size);
            for (long i = 0; i < size; i++) result.add(literal(type, i));
            return List.copyOf(result);
        }
        var rounded = ceilingDivide(producer);
        if (rounded != null) return rounded;
        if (producer.operation() instanceof IndexOperation.Gather)
            return gather(size, known.get(inputs.getFirst()), known.get(inputs.getLast()));
        if (inputs.isEmpty() || inputs.stream().anyMatch(value -> known.get(value) == null)) return null;
        var first = known.get(inputs.getFirst());
        return switch (producer.operation()) {
            case IndexOperation.DescriptorRange range -> {
                if (first.getFirst().symbolic() != null) yield null;
                var result = new ArrayList<Extent>(size);
                long start = first.getFirst().literal();
                for (long i = 0; i < size; i++) result.add(literal(type, start + i * range.step()));
                yield List.copyOf(result);
            }
            case IndexOperation.Contiguous _, Operation.Reshape _, Operation.ExpandDims _, Operation.Squeeze _ -> first;
            case Operation.Expand _ -> first.size() == 1 ? java.util.Collections.nCopies(size, first.getFirst()) : first;
            case IndexOperation.Concat _ -> inputs.stream().flatMap(input -> known.get(input).stream()).toList();
            case IndexOperation.Select select -> List.of(first.get(index(first, select.index())));
            case IndexOperation.Slice slice -> {
                var spec = slice.slice();
                if (spec.axes().isEmpty()) yield first;
                var result = new ArrayList<Extent>();
                for (long i = 0; i < spec.lengths().getFirst(); i++)
                    result.add(first.get(Math.toIntExact(spec.starts().getFirst() + spec.steps().getFirst() * i)));
                yield List.copyOf(result);
            }
            case Operation.Cast cast -> {
                if (cast.targetDataType() == DataType.INT64 || inputs.getFirst().descriptor().dataType() == DataType.INT32) yield first;
                yield first.stream().map(e -> e.symbolic() == null ? literal(type, e.literal()).requiring(e.evidence())
                        : e.requiring(Evidence.NARROWED)).toList();
            }
            case ElementwiseOperation.PositiveIntDivide(var divisor) -> quotient(type, first, divisor);
            case Operation.Add _, Operation.Sub _, Operation.Mul _, ElementwiseOperation.Maximum _ ->
                    arithmetic(producer.operation(), type, size, first, known.get(inputs.get(1)));
            case ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE ->
                    arithmetic(producer.operation(), type, size, first, known.get(inputs.get(1)));
            case ElementwiseOperation.ScalarAdd add ->
                    arithmetic(new Operation.Add(), type, size, first, List.of(literal(type, integer(add.value()))));
            case ElementwiseOperation.ScalarSub sub ->
                    arithmetic(new Operation.Sub(), type, size, first, List.of(literal(type, integer(sub.value()))));
            case ElementwiseOperation.ScalarMul mul ->
                    arithmetic(new Operation.Mul(), type, size, first, List.of(literal(type, integer(mul.value()))));
            case Operation.Neg _ -> first.stream().allMatch(e -> e.symbolic() == null)
                    ? first.stream().map(e -> literal(type, -e.literal()).requiring(e.evidence())).toList() : null;
            case ReductionOperation.Prod prod -> {
                var value = new Extent(1, null);
                if (prod.axes().isEmpty()) yield first;
                for (var factor : first) {
                    value = arithmetic(new Operation.Mul(), type, value, factor);
                    if (value == null) yield null;
                }
                yield List.of(value);
            }
            default -> null;
        };
    }

    private static List<Extent> gather(int size, List<Extent> source, List<Extent> positions) {
        if (source == null) return null;
        if (positions != null) {
            for (var index : positions)
                if (index.symbolic() == null && (index.literal() < 0 || index.literal() >= source.size())) return null;
            if (positions.stream().allMatch(index -> index.symbolic() == null)) {
                return positions.stream().map(index -> source.get((int) index.literal()).requiring(index.evidence())).toList();
            }
        }
        if (source.isEmpty()) return null;
        // All successful reads select the same extent, but the original indices
        // must still be checked. This includes a scalar guard reading a one-cell zero.
        var value = source.getFirst();
        return source.stream().allMatch(value::equals) ? java.util.Collections.nCopies(size, value.requiring(Evidence.GUARDED)) : null;
    }

    // Recover an overflow-safe expansion of ceil(n / d): q + INT64(n > q*d).
    private List<Extent> ceilingDivide(TensorProducer producer) {
        if (!(producer.operation() instanceof Operation.Add) || producer.inputs().size() != 2
                || producer.outputDescriptors().getFirst().dataType() != DataType.INT64) return null;
        var quotient = producer.inputs().getFirst();
        var divide = producerOf(quotient);
        var cast = producerOf(producer.inputs().getLast());
        if (divide == null || !(divide.operation() instanceof ElementwiseOperation.PositiveIntDivide division)
                || cast == null || !(cast.operation() instanceof Operation.Cast)) return null;
        var dividend = divide.inputs().getFirst();
        var comparison = producerOf(cast.inputs().getFirst());
        if (comparison == null || !(comparison.operation() instanceof ElementwiseOperation.GreaterThan)
                || comparison.inputs().getFirst() != dividend) return null;
        var product = producerOf(comparison.inputs().getLast());
        if (product == null || !(product.operation() instanceof Operation.Mul)
                || product.inputs().getFirst() != quotient) return null;
        var divisor = known.get(product.inputs().getLast());
        if (divisor == null || divisor.size() != 1 || divisor.getFirst().symbolic() != null
                || divisor.getFirst().literal() != division.divisor()) return null;
        var values = known.get(dividend);
        if (values == null) return null;
        var rounded = new ArrayList<Extent>(values.size());
        for (var value : values) {
            var evidence = value.evidence().and(divisor.getFirst().evidence());
            if (value.symbolic() == null) {
                if (value.literal() < 0) return null;
                rounded.add(new Extent(Math.ceilDiv(value.literal(), division.divisor()), null, evidence));
            } else {
                if (minimum(value.symbolic()) < 0) return null;
                rounded.add(new Extent(0, DimensionExpressions.ceilingDivide(value.symbolic(), division.divisor()), evidence));
            }
        }
        return List.copyOf(rounded);
    }

    private static TensorProducer producerOf(Tensor tensor) {
        return tensor.provenance().map(p -> p.producer()).orElse(null);
    }

    private static List<Extent> quotient(DataType type, List<Extent> dividend, long divisor) {
        var result = new ArrayList<Extent>(dividend.size());
        for (var value : dividend) {
            if (value.symbolic() == null) result.add(literal(type, value.literal() / divisor).requiring(value.evidence()));
            else {
                if (type != DataType.INT64 || minimum(value.symbolic()) < 0) return null;
                result.add(new Extent(0, DimensionExpressions.floorDivide(value.symbolic(), divisor), value.evidence()));
            }
        }
        return List.copyOf(result);
    }

    private static List<Extent> arithmetic(Operation operation, DataType type, int size, List<Extent> left, List<Extent> right) {
        var result = new ArrayList<Extent>(size);
        for (int i = 0; i < size; i++) {
            var value = arithmetic(operation, type, left.get(left.size() == 1 ? 0 : i), right.get(right.size() == 1 ? 0 : i));
            if (value == null) return null;
            result.add(value);
        }
        return List.copyOf(result);
    }

    private static Extent arithmetic(Operation operation, DataType type, Extent a, Extent b) {
        if (a.symbolic() == null && b.symbolic() == null) {
            long value = switch (operation) {
                case Operation.Add _ -> a.literal() + b.literal();
                case Operation.Sub _ -> a.literal() - b.literal();
                case ElementwiseOperation.Maximum _ -> Math.max(a.literal(), b.literal());
                case ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE -> b.literal() == 0 ? 0 : a.literal() / b.literal();
                default -> a.literal() * b.literal();
            };
            return literal(type, value).requiring(a.evidence().and(b.evidence()));
        }
        if (type != DataType.INT64) return null;
        var dimension = switch (operation) {
            case Operation.Add _ -> a.symbolic() == null ? DimensionExpressions.addConstant(b.symbolic(), a.literal())
                    : b.symbolic() == null ? DimensionExpressions.addConstant(a.symbolic(), b.literal())
                    : DimensionExpressions.add(a.symbolic(), b.symbolic());
            case Operation.Sub _ -> b.symbolic() == null && b.literal() != Long.MIN_VALUE
                    ? DimensionExpressions.addConstant(a.symbolic(), -b.literal()) : null;
            case ElementwiseOperation.Maximum _ -> a.symbolic() == null && a.literal() == 0 ? clampToZero(b.symbolic())
                    : b.symbolic() == null && b.literal() == 0 ? clampToZero(a.symbolic()) : null;
            case ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE ->
                    b.symbolic() == null && b.literal() > 0 && minimum(a.symbolic()) >= 0
                            ? DimensionExpressions.floorDivide(a.symbolic(), b.literal()) : null;
            default -> a.literal() < 0 || b.literal() < 0 ? null : DimensionExpressions.multiply(a.dimension(), b.dimension());
        };
        return dimension == null ? null : new Extent(0, dimension, a.evidence().and(b.evidence()));
    }

    private static Dimension clampToZero(Dimension dimension) {
        if (minimum(dimension) >= 0) return dimension;
        if (!(dimension instanceof ExpressionDimension formula)
                || !(formula.expression() instanceof DimensionExpression.LinearCombination linear)) return null;
        long offset = linear.offset();
        var base = DimensionExpressions.addConstant(dimension, offset == Long.MIN_VALUE ? Long.MAX_VALUE : -offset);
        if (offset == Long.MIN_VALUE) base = DimensionExpressions.addConstant(base, 1);
        return DimensionExpressions.clampedShift(base, offset);
    }

    private static Extent literal(DataType type, long value) {
        return new Extent(type == DataType.INT32 ? (int) value : value, null);
    }

    private static int index(List<Extent> values, long index) {
        return Math.toIntExact(IndexInference.normalizeSelectIndex(new StaticDimension(values.size()), 0, index));
    }

    private static boolean integer(DataType type) { return type == DataType.INT32 || type == DataType.INT64; }
    private static long integer(ScalarValue value) {
        return value.dataType() == DataType.INT32 ? value.int32Value() : value.int64Value();
    }
}
