package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.ShapeTransforms;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/** Pure logical indexing rules shared by producers and descriptor-only callers.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="indexInference"}
 *
 */
public final class IndexInference {
    private IndexInference() {}

    /**
     * Validates ordered input descriptors and infers canonical output slots. Checks logical movement, composition and indexed-update shape constraints without reading index values. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var outputs = IndexInference.infer(new IndexOperation.Select(1, -1), List.of(input));
     * // One FLOAT32 [2] descriptor: select the last column, without reading values.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(IndexOperation operation, List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(inputs, "inputs");
        int expected = switch (operation) {
            case IndexOperation.Iota ignored -> 0;
            case IndexOperation.DescriptorRange ignored -> 2;
            case IndexOperation.UnsignedBinary ignored -> 2;
            case IndexOperation.Gather ignored -> 2;
            case IndexOperation.ExpandChecked ignored -> 2;
            case IndexOperation.GatherElements ignored -> 2;
            case IndexOperation.GatherNd ignored -> 2;
            case IndexOperation.ReverseSequence ignored -> 2;
            case IndexOperation.BoundaryPad p -> p.mode() == IndexOperation.PadMode.CONSTANT ? 2 : 1;
            case IndexOperation.SliceUpdate ignored -> 2;
            case IndexOperation.PrefixUpdate ignored -> 2;
            case IndexOperation.ScatterAdd ignored -> 3;
            case IndexOperation.ScatterElements ignored -> 3;
            case IndexOperation.ScatterNd ignored -> 3;
            case IndexOperation.Concat ignored -> -1;
            case IndexOperation.Stack ignored -> -1;
            default -> 1;
        };
        if ((expected < 0 && inputs.isEmpty()) || (expected >= 0 && inputs.size() != expected)) {
            throw new IllegalArgumentException("invalid ordinary descriptor cardinality");
        }
        for (TensorDescriptor input : inputs) Objects.requireNonNull(input, "input descriptor");
        TensorDescriptor first = operation instanceof IndexOperation.Iota iota
                ? new TensorDescriptor(iota.dataType(), iota.shape()) : inputs.getFirst();
        Shape shape = first.shape();
        Shape result = switch (operation) {
            case IndexOperation.Iota p -> p.shape();
            case IndexOperation.EncodedCast p -> {
                if (first.narrowInteger().isPresent() || first.encodedDataType().orElse(null) != p.source())
                    throw new IllegalArgumentException("EncodedCast source does not match " + first);
                yield shape;
            }
            case IndexOperation.LogicalBitCast p -> {
                if (!p.source().hasSameElementType(first))
                    throw new IllegalArgumentException("LogicalBitCast source does not match " + first);
                yield shape;
            }
            case IndexOperation.UnsignedBinary p -> {
                if (first.encodedDataType().orElse(null) != p.format() || !first.hasSameElementType(inputs.get(1)))
                    throw new IllegalArgumentException("UnsignedBinary requires two " + p.format() + " operands");
                yield ShapeBroadcast.broadcast(shape, inputs.get(1).shape());
            }
            case IndexOperation.NarrowIntegerCast ignored -> {
                if (first.encodedDataType().isPresent()) throw OperationInference.unsupportedEncoded(operation, first);
                yield shape;
            }
            case IndexOperation.DescriptorRange range -> {
                if (first.narrowInteger().isPresent()) throw OperationInference.unsupportedNarrow(operation, first);
                if (first.encodedDataType().isPresent()) throw OperationInference.unsupportedEncoded(operation, first);
                if (!shape.equals(Shape.scalar()) || !first.dataType().isIntegral() || !first.equals(inputs.get(1))
                        || first.dataType() == DataType.INT32 && range.step() != (int) range.step())
                    throw new IllegalArgumentException("Range requires matching integer scalar bounds and step");
                yield range.shape();
            }
            case IndexOperation.ShapeOf p -> {
                if (!shape.isRanked()) yield Shape.ofDimensions(unknownExtent());
                if (p.start() < 0 || p.end() < p.start() || p.end() > shape.rank())
                    throw new IllegalArgumentException("Invalid shape axis range: " + p.start() + ".." + p.end());
                yield Shape.of(p.end() - p.start());
            }
            case IndexOperation.ExpandChecked p -> {
                if (!inputs.get(1).equals(new TensorDescriptor(DataType.INT64, Shape.of(p.requested().rank()))))
                    throw new IllegalArgumentException("Expand shape operand must be a matching INT64 vector");
                yield ShapeBroadcast.broadcast(shape, p.requested());
            }
            case IndexOperation.ReshapeChecked p -> {
                var target = p.targetShape();
                for (int axis = 0; axis < target.rank(); axis++) {
                    if (axis != p.inferredAxis() && target.dimension(axis).equals(new StaticDimension(0)))
                        throw new IllegalArgumentException("Cannot infer reshape size when the requested extents have product zero");
                }
                yield ShapeTransforms.reshape(shape, target);
            }
            case IndexOperation.Contiguous ignored -> shape;
            case IndexOperation.Permute p -> permutation(shape, p.axes());
            case IndexOperation.Slice p -> slicedShape(shape, p.slice());
            case IndexOperation.SliceUpdate p -> {
                TensorDescriptor update = inputs.get(1);
                matchingUpdate(first, update);
                Shape selected = slicedShape(shape, p.slice());
                if (!selected.equals(update.shape())) {
                    throw new IllegalArgumentException("slice update shape must match base Shape with selected axes replaced: expected=" + selected + ", actual=" + update.shape());
                }
                yield shape;
            }
            case IndexOperation.Crop p -> {
                cropBounds(shape, p.targetShape(), p.prefixShape(), false);
                yield p.targetShape();
            }
            case IndexOperation.PrefixUpdate p -> {
                matchingUpdate(first, inputs.get(1));
                cropBounds(shape, inputs.get(1).shape(), p.prefixShape(), true);
                yield shape;
            }
            case IndexOperation.Select p -> {
                if (!shape.isRanked()) yield shape;
                int axis = shape.normalizeAxis(p.axis());
                normalizeSelectIndex(shape.dimension(axis), axis, p.index());
                var dimensions = new ArrayList<>(shape.dimensions());
                dimensions.remove(axis);
                yield Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
            }
            case IndexOperation.Gather p -> {
                indexType("gather", inputs.get(1));
                if (!shape.isRanked()) yield shape;
                int axis = shape.normalizeAxis(p.axis());
                Shape indices = inputs.get(1).shape();
                yield indices.isRanked() ? gatherShape(shape, indices, axis) : indices;
            }
            case IndexOperation.GatherElements p -> {
                indexType("gatherElements", inputs.get(1));
                Shape indices = inputs.get(1).shape();
                if (shape.isRanked()) {
                    int axis = shape.normalizeAxis(p.axis());
                    if (indices.isRanked()) elementsShape("gatherElements", shape, indices, axis);
                } else if (indices.isRanked()) indices.normalizeAxis(p.axis());
                yield indices;
            }
            case IndexOperation.GatherNd p -> {
                indexType("gatherNd", inputs.get(1));
                yield ndShape("gatherNd", shape, inputs.get(1).shape(), p.batchDimensions(), 1);
            }
            case IndexOperation.ReverseSequence p -> {
                int batch = shape.normalizeAxis(p.batchAxis()), time = shape.normalizeAxis(p.timeAxis());
                var lengths = inputs.get(1);
                if (batch == time || lengths.dataType() != DataType.INT64 || lengths.hasLogicalFormat() || lengths.shape().rank() != 1
                        || knownDifferent(shape.dimension(batch), lengths.shape().dimension(0)))
                    throw new IllegalArgumentException("ReverseSequence needs distinct axes and one INT64 length per batch item");
                yield shape;
            }
            case IndexOperation.TupleWidth p -> {
                indexType("TupleWidth", first);
                if (p.width() < 0) throw new IllegalArgumentException("Tuple tensor requires a nonnegative width");
                if (!shape.isRanked()) yield shape;
                if (shape.rank() == 0 || shape.dimension(-1).staticSize().orElse(p.width()) != p.width())
                    throw new IllegalArgumentException("Tuple tensor requires last extent " + p.width());
                var dims = shape.dimensions().toArray(Dimension[]::new);
                dims[dims.length - 1] = new StaticDimension(p.width());
                yield Shape.ofDimensions(dims);
            }
            case IndexOperation.ScatterAdd p -> {
                TensorDescriptor indices = inputs.get(1), updates = inputs.get(2);
                indexType("scatterAdd", indices);
                matchingType("scatterAdd", first, updates);
                if (first.narrowInteger().isPresent()) throw OperationInference.unsupportedNarrow(operation, first);
                if (first.encodedDataType().isPresent()) throw OperationInference.unsupportedEncoded(operation, first);
                if (first.dataType() == DataType.BOOL) throw new IllegalArgumentException("scatterAdd data type must be numeric: BOOL");
                Shape expectedShape = gatherShape(shape, indices.shape(), shape.normalizeAxis(p.axis()));
                if (!updates.shape().equals(expectedShape)) throw new IllegalArgumentException("scatterAdd updates shape must match gather result shape: expected=" + expectedShape + ", actual=" + updates.shape());
                yield shape;
            }
            case IndexOperation.ScatterElements p -> {
                TensorDescriptor indices = inputs.get(1), updates = inputs.get(2);
                scatterTypes("scatterElements", first, indices, updates, p.reduction());
                if (shape.isRanked()) {
                    int axis = shape.normalizeAxis(p.axis());
                    if (indices.shape().isRanked()) elementsShape("scatterElements", shape, indices.shape(), axis);
                } else if (indices.shape().isRanked()) indices.shape().normalizeAxis(p.axis());
                updatesShape("scatterElements", "indices", indices.shape(), updates.shape());
                yield shape;
            }
            case IndexOperation.ScatterNd p -> {
                scatterTypes("scatterNd", first, inputs.get(1), inputs.get(2), p.reduction());
                Shape expectedShape = ndShape("scatterNd", shape, inputs.get(1).shape(), p.batchDimensions(), 0);
                updatesShape("scatterNd", "indices prefix plus data suffix", expectedShape, inputs.get(2).shape());
                yield shape;
            }
            case IndexOperation.OneHot p -> {
                indexType("oneHot", first);
                if (p.depth() <= 0) throw new IllegalArgumentException("depth must be positive: " + p.depth());
                if (!shape.isRanked()) yield shape;
                var dimensions = new ArrayList<>(shape.dimensions());
                dimensions.add(new StaticDimension(p.depth()));
                yield Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
            }
            case IndexOperation.Concat p -> composition(inputs, p.axis(), false);
            case IndexOperation.Stack p -> composition(inputs, p.axis(), true);
            case IndexOperation.Pad p -> {
                if (p.before().size() != shape.rank()) throw new IllegalArgumentException("padding before length " + p.before().size() + " must equal input rank " + shape.rank());
                if (p.after().size() != shape.rank()) throw new IllegalArgumentException("padding after length " + p.after().size() + " must equal input rank " + shape.rank());
                for (int i = 0; i < shape.rank(); i++) {
                    if (p.before().get(i) < 0) throw new IllegalArgumentException("before[" + i + "] must be non-negative: " + p.before().get(i));
                    if (p.after().get(i) < 0) throw new IllegalArgumentException("after[" + i + "] must be non-negative: " + p.after().get(i));
                }
                if (p.constantValue().dataType() != first.dataType()) throw new IllegalArgumentException("padding constant data type " + p.constantValue().dataType() + " must match input data type " + first.dataType());
                if (first.narrowInteger().isPresent()) {
                    var format = first.narrowInteger().orElseThrow();
                    int fill = p.constantValue().int32Value();
                    if (fill < format.minValue() || fill > format.maxValue())
                        throw new IllegalArgumentException("Padding constant is outside " + format + " range");
                }
                if (first.encodedDataType().isPresent()) {
                    var format = first.encodedDataType().orElseThrow();
                    long fill = format.unsigned() ? p.constantValue().int64Value() : p.constantValue().int32Value();
                    if (!format.isCanonical(fill))
                        throw new IllegalArgumentException("Padding constant is outside " + format + " code range");
                }
                Dimension[] dimensions = new Dimension[shape.rank()];
                for (int i = 0; i < dimensions.length; i++) dimensions[i] = DimensionExpressions.addConstant(DimensionExpressions.addConstant(shape.dimension(i), p.before().get(i)), p.after().get(i));
                yield Shape.ofDimensions(dimensions);
            }
            case IndexOperation.BoundaryPad p -> {
                if (p.before().size() != shape.rank() || p.after().size() != shape.rank())
                    throw new IllegalArgumentException("Pad widths must match input rank");
                if (p.mode() == IndexOperation.PadMode.CONSTANT) {
                    var fill = inputs.get(1);
                    matchingType("Pad", first, fill);
                    if (fill.shape().rank() != 0) throw new IllegalArgumentException("Pad fill must be scalar");
                }
                var dims = new Dimension[shape.rank()];
                for (int i = 0; i < dims.length; i++) {
                    long before = p.before().get(i), after = p.after().get(i);
                    var extent = shape.dimension(i);
                    if (extent instanceof StaticDimension fixed) {
                        long crop = Math.negateExact(Math.addExact(Math.min(before, 0), Math.min(after, 0)));
                        if (crop > fixed.size()) throw new IllegalArgumentException("Pad crops beyond axis " + i);
                        if (crop == fixed.size() && (before > 0 || after > 0) && p.mode() != IndexOperation.PadMode.CONSTANT)
                            throw new IllegalArgumentException("Nonconstant Pad cannot extend an empty axis " + i);
                    }
                    dims[i] = DimensionExpressions.addConstant(extent, Math.addExact(before, after));
                }
                yield Shape.ofDimensions(dims);
            }
            case IndexOperation.Tile p -> {
                if (p.repeats().size() != shape.rank()) throw new IllegalArgumentException("tile repeats length " + p.repeats().size() + " must equal input rank " + shape.rank());
                for (int i = 0; i < shape.rank(); i++) if (p.repeats().get(i) < 0) throw new IllegalArgumentException("repeats[" + i + "] must be nonnegative: " + p.repeats().get(i));
                Dimension[] dimensions = new Dimension[shape.rank()];
                for (int i = 0; i < dimensions.length; i++) dimensions[i] = DimensionExpressions.multiply(shape.dimension(i), p.repeats().get(i));
                yield Shape.ofDimensions(dimensions);
            }
        };
        return List.of(switch (operation) {
            case IndexOperation.NarrowIntegerCast cast -> new TensorDescriptor(cast.format(), result);
            case IndexOperation.EncodedCast cast -> cast.target() == null
                    ? new TensorDescriptor(cast.ordinaryTarget(), result) : new TensorDescriptor(cast.target(), result);
            case IndexOperation.LogicalBitCast cast -> cast.target().withShape(result);
            case IndexOperation.UnsignedBinary p -> p.kind().comparison()
                    ? new TensorDescriptor(DataType.BOOL, result) : first.withShape(result);
            case IndexOperation.OneHot ignored -> new TensorDescriptor(DataType.BOOL, result);
            case IndexOperation.ShapeOf ignored -> new TensorDescriptor(DataType.INT64, result);
            default -> first.withShape(result);
        });
    }

    private static Dimension unknownExtent() {
        return DimensionExpressions.unknown(0, Optional.empty());
    }

    private static Shape permutation(Shape shape, List<Integer> axes) {
        if (!shape.isRanked()) {
            if (axes.size() == 1 && axes.getFirst() == Integer.MIN_VALUE) return shape;
            int rank = axes.size();
            var seen = new boolean[rank];
            var dimensions = new Dimension[rank];
            for (int i = 0; i < rank; i++) {
                checkedAxis("permutation", axes.get(i), rank, i, seen);
                dimensions[i] = unknownExtent();
            }
            return Shape.ofDimensions(dimensions);
        }
        if (axes.size() != shape.rank()) throw new IllegalArgumentException("permutation axis count " + axes.size() + " must equal input rank " + shape.rank());
        boolean[] seen = new boolean[shape.rank()];
        Dimension[] dimensions = new Dimension[shape.rank()];
        for (int i = 0; i < dimensions.length; i++) {
            int axis = checkedAxis("permutation", axes.get(i), shape.rank(), i, seen);
            dimensions[i] = shape.dimension(axis);
        }
        return Shape.ofDimensions(dimensions);
    }

    /**
     * Normalizes a possibly negative coordinate against a static selected extent. For extent 5, -1 becomes 4. A dynamic extent permits only non-negative coordinates, with upper bounds deferred.
     * <pre>{@code
     * var extent = new StaticDimension(5);
     * long index = IndexInference.normalizeSelectIndex(extent, 0, -1);
     * // index is 4; coordinate metadata only, with no tensor dtype.
     * }</pre>
     *
     * @param selected non-null selected dimension, static or symbolic
     * @param axis logical axis used in diagnostic messages
     * @param index caller coordinate, negative only when a static extent is available
     * @return non-negative normalized coordinate
     * @throws IndexOutOfBoundsException if the coordinate lies outside a static extent
     * @throws IllegalArgumentException if a negative coordinate cannot be normalized against a symbolic extent
     */
    public static long normalizeSelectIndex(Dimension selected, int axis, long index) {
        if (selected instanceof StaticDimension s) {
            long normalized = index < 0 ? index + s.size() : index;
            if (normalized < 0 || normalized >= s.size()) throw new IndexOutOfBoundsException("select index " + index + " is outside axis " + axis + " extent " + s.size());
            return normalized;
        }
        if (index < 0) throw new IllegalArgumentException("select index " + index + " cannot be normalized against dynamic axis " + axis);
        return index;
    }

    private static void indexType(String name, TensorDescriptor indices) {
        if (indices.hasLogicalFormat() || (indices.dataType() != DataType.INT32 && indices.dataType() != DataType.INT64))
            throw new IllegalArgumentException(name + " indices must have ordinary INT32 or INT64 data type: " + indices);
    }

    private static void matchingType(String name, TensorDescriptor data, TensorDescriptor updates) {
        if (!data.hasSameElementType(updates))
            throw new IllegalArgumentException(name + " element types must match: " + data + " and " + updates);
    }

    private static void scatterTypes(String name, TensorDescriptor data, TensorDescriptor indices, TensorDescriptor updates, ScatterReduction reduction) {
        indexType(name, indices);
        matchingType(name, data, updates);
        if (data.dataType() == DataType.BOOL && reduction != ScatterReduction.NONE) throw new IllegalArgumentException(name + " BOOL data supports only NONE reduction: " + reduction);
        if (data.encodedDataType().isPresent() && reduction != ScatterReduction.NONE)
            throw new IllegalArgumentException(name + " encoded data supports only NONE reduction: " + reduction);
        if (data.narrowInteger().isPresent() && reduction != ScatterReduction.NONE
                && reduction != ScatterReduction.MIN && reduction != ScatterReduction.MAX)
            throw new IllegalArgumentException(name + " narrow integer data does not support " + reduction
                    + "; cast to an ordinary numeric type first");
    }

    private static Shape gatherShape(Shape data, Shape indices, int axis) {
        var dimensions = new ArrayList<Dimension>(data.rank() - 1 + indices.rank());
        dimensions.addAll(data.dimensions().subList(0, axis));
        dimensions.addAll(indices.dimensions());
        dimensions.addAll(data.dimensions().subList(axis + 1, data.rank()));
        return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
    }

    private static void elementsShape(String name, Shape data, Shape indices, int axis) {
        if (indices.rank() != data.rank()) throw new IllegalArgumentException(name + " indices rank must match data rank: expected=" + data.rank() + ", actual=" + indices.rank());
        for (int i = 0; i < data.rank(); i++) {
            // Unknown extents are rechecked by concrete inference during graph specialization.
            if (i != axis && data.dimension(i) instanceof StaticDimension limit
                    && indices.dimension(i) instanceof StaticDimension extent && extent.size() > limit.size()) {
                throw new IllegalArgumentException(name + " indices dimension at axis " + i
                        + " must not exceed data: maximum=" + limit.size() + ", actual=" + extent.size());
            }
        }
    }

    private static void updatesShape(String name, String geometry, Shape expected, Shape actual) {
        if (!actual.isRanked() || !expected.isRanked()) return; // Rechecked with concrete operands.
        if (actual.rank() != expected.rank()) throw new IllegalArgumentException(name + " updates rank must match "
                + geometry + ": expected=" + expected.rank() + ", actual=" + actual.rank());
        for (int axis = 0; axis < expected.rank(); axis++) {
            if (knownDifferent(expected.dimension(axis), actual.dimension(axis))) {
                throw new IllegalArgumentException(name + " updates dimension at axis " + axis + " must match "
                        + geometry + ": expected=" + expected.dimension(axis) + ", actual=" + actual.dimension(axis));
            }
        }
    }

    private static boolean knownDifferent(Dimension expected, Dimension actual) {
        return expected.isStatic() && actual.isStatic() && !expected.equals(actual);
    }

    private static Shape ndShape(String name, Shape data, Shape indices, int batch, int minimumDepth) {
        if (indices.equals(Shape.scalar())) throw new IllegalArgumentException(name + " indices rank must be at least 1");
        if (batch < 0) throw new IllegalArgumentException("batchDimensions must be non-negative: " + batch);
        if (indices.isRanked() && batch >= indices.rank())
            throw new IllegalArgumentException(name + " batchDimensions must be less than indices rank: batchDimensions=" + batch + ", indicesRank=" + indices.rank());
        if (data.isRanked() && batch >= data.rank())
            throw new IllegalArgumentException(name + " batchDimensions must be less than data rank: batchDimensions=" + batch + ", dataRank=" + data.rank());
        if (!indices.isRanked() || !data.isRanked()) return Shape.unranked();
        for (int i = 0; i < batch; i++) if (knownDifferent(data.dimension(i), indices.dimension(i))) throw new IllegalArgumentException(name + " batch dimension at axis " + i + " must match data: expected=" + data.dimension(i) + ", actual=" + indices.dimension(i));
        if (!(indices.dimension(indices.rank() - 1) instanceof StaticDimension s)) throw new IllegalArgumentException(name + " tuple depth must be statically known");
        long depth = s.size();
        int maximum = data.rank() - batch;
        if (depth < minimumDepth || depth > maximum)
            throw new IllegalArgumentException(name + " tuple depth " + depth + " is outside [" + minimumDepth + ", " + maximum + "]");
        var dimensions = new ArrayList<Dimension>(Math.addExact(indices.rank() - 1, data.rank() - batch - (int) depth));
        dimensions.addAll(indices.dimensions().subList(0, indices.rank() - 1));
        dimensions.addAll(data.dimensions().subList(batch + (int) depth, data.rank()));
        return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
    }

    private static Shape composition(List<TensorDescriptor> inputs, int rawAxis, boolean stack) {
        String name = stack ? "stack" : "concat";
        TensorDescriptor first = inputs.getFirst();
        Shape shape = first.shape();
        int axis = !shape.isRanked() ? -1 : stack ? insertionAxis(rawAxis, shape.rank()) : existingAxis(name, rawAxis, shape.rank());
        boolean ranked = axis >= 0;
        for (int i = 1; i < inputs.size(); i++) {
            TensorDescriptor input = inputs.get(i);
            matchingType(name, first, input);
            if (!input.shape().isRanked()) {
                ranked = false;
                continue;
            }
            if (axis < 0) continue;
            if (stack) {
                if (!input.shape().equals(shape)) throw new IllegalArgumentException("stack inputs must have identical shapes: inputs[" + i + "] differs from inputs[0]");
            } else {
                if (input.shape().rank() != shape.rank()) throw new IllegalArgumentException("concat inputs must have matching ranks: inputs[" + i + "] has " + input.shape().rank() + ", expected " + shape.rank());
                // Equal rank is known even when matching the non-concat extents
                // still has to be checked with concrete operand descriptors.
                for (int a = 0; a < shape.rank(); a++) {
                    if (a != axis && knownDifferent(shape.dimension(a), input.shape().dimension(a)))
                        throw new IllegalArgumentException("concat inputs differ at non-concat axis " + a + ": inputs[" + i + "]");
                }
            }
        }
        if (!ranked) return Shape.unranked();
        var dimensions = new ArrayList<>(shape.dimensions());
        if (stack) dimensions.add(axis, new StaticDimension(inputs.size()));
        else {
            Dimension extent = new StaticDimension(0);
            for (TensorDescriptor input : inputs) extent = DimensionExpressions.add(extent, input.shape().dimension(axis));
            dimensions.set(axis, extent);
        }
        return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
    }

    private static int insertionAxis(int axis, int rank) {
        long normalized = axis < 0 ? (long) axis + rank + 1 : axis;
        if (normalized < 0 || normalized > rank) throw new IndexOutOfBoundsException("stack axis " + axis + " is outside insertion range for shape rank " + rank);
        return (int) normalized;
    }

    private static int existingAxis(String name, int axis, int rank) {
        long normalized = axis < 0 ? (long) axis + rank : axis;
        if (normalized < 0 || normalized >= rank) throw new IndexOutOfBoundsException(name + " axis " + axis + " is outside shape rank " + rank);
        return (int) normalized;
    }

    private static void matchingUpdate(TensorDescriptor base, TensorDescriptor update) {
        matchingType("slice update", base, update);
        if (base.shape().rank() != update.shape().rank()) throw new IllegalArgumentException("slice update rank must match base rank: base=" + base.shape().rank() + ", update=" + update.shape().rank());
    }

    private static void cropBounds(Shape input, Shape target, Shape prefix, boolean update) {
        if (target.rank() != input.rank()) throw new IllegalArgumentException("crop target rank must match input rank: input=" + input.rank() + ", target=" + target.rank());
        if (prefix.rank() != input.rank()) throw new IllegalArgumentException(update ? "slice update prefix rank must match base rank: base=" + input.rank() + ", prefix=" + prefix.rank() : "crop prefix rank must match input rank: input=" + input.rank() + ", prefix=" + prefix.rank());
        for (int i = 0; i < input.rank(); i++) {
            if (input.dimension(i) instanceof StaticDimension in && prefix.dimension(i) instanceof StaticDimension p && target.dimension(i) instanceof StaticDimension t && Math.addExact(p.size(), t.size()) > in.size()) {
                throw new IllegalArgumentException(update ? "slice update region exceeds base extent at axis " + i + ": base=" + in.size() + ", prefix=" + p.size() + ", update=" + t.size() : "crop region exceeds input extent at axis " + i + ": input=" + in.size() + ", prefix=" + p.size() + ", target=" + t.size());
            }
        }
    }

    private static Shape slicedShape(Shape shape, SliceSpec slice) {
        if (!shape.isRanked()) return shape;
        Dimension[] dimensions = shape.dimensions().toArray(Dimension[]::new);
        for (int i = 0; i < slice.axes().size(); i++) {
            int axis = slice.axes().get(i);
            if (axis >= shape.rank()) throw new IllegalArgumentException("slice axis " + axis + " at index " + i + " is outside rank " + shape.rank());
            long length = slice.lengths().get(i);
            if (length > 0) {
                long start = slice.starts().get(i);
                long last = Math.addExact(start, Math.multiplyExact(length - 1, slice.steps().get(i)));
                if (shape.dimension(axis) instanceof StaticDimension s && (start >= s.size() || last >= s.size())) throw new IllegalArgumentException("slice by length coordinates at index " + i + " do not fit input extent " + s.size() + ": start=" + start + ", length=" + length + ", step=" + slice.steps().get(i));
            }
            dimensions[axis] = new StaticDimension(length);
        }
        return Shape.ofDimensions(dimensions);
    }

    private static int checkedAxis(String name, int raw, int rank, int index, boolean[] seen) {
        long normalized = raw < 0 ? (long) raw + rank : raw;
        if (normalized < 0 || normalized >= rank) throw new IllegalArgumentException(name + " axis " + raw + " at index " + index + " is outside rank " + rank);
        int axis = (int) normalized;
        if (seen[axis]) throw new IllegalArgumentException(name + " contains duplicate normalized axis " + axis + " at index " + index);
        seen[axis] = true;
        return axis;
    }

    /** Normalizes end-based slicing; only selected axes must be static.
     * <pre>{@code
     * var shape = Shape.of(2, 6);
     * var spec = IndexInference.slice(shape, new long[]{1}, new long[]{6},
     *         new int[]{1}, new long[]{2});
     * // Axis 1 selects coordinates [1,3,5]: start 1, length 3, step 2.
     * // A tensor sliced with this metadata would have shape [2,3]; dtype is unchanged.
     * }</pre>
     * @param shape non-null source shape
     * @param starts non-null starts, paired positionally with ends, axes and steps
     * @param ends non-null exclusive end bounds, interpreted and clipped for each step direction
     * @param axes non-null unique source axes; negative axes count from the end
     * @param steps non-null non-zero signed increments, one per selected axis
     * @return immutable normalized slice with canonical start zero on empty axes
     * @throws IllegalArgumentException if array lengths differ, axes repeat, a step is zero or a selected extent is symbolic
     * @throws IndexOutOfBoundsException if an axis is outside the source rank
     * @throws ArithmeticException if exact coordinate arithmetic overflows
     */
    public static SliceSpec slice(Shape shape, long[] starts, long[] ends, int[] axes, long[] steps) {
        sliceArrays(starts, ends, axes, steps, "ends");
        var outStarts = new ArrayList<Long>(starts.length);
        var lengths = new ArrayList<Long>(starts.length);
        var outAxes = new ArrayList<Integer>(starts.length);
        var outSteps = new ArrayList<Long>(starts.length);
        boolean[] seen = new boolean[shape.rank()];
        for (int i = 0; i < starts.length; i++) {
            int axis = checkedAxis("slice", axes[i], shape.rank(), i, seen);
            long step = steps[i];
            if (step == 0) throw new IllegalArgumentException("steps[" + i + "] must be non-zero: 0");
            if (!(shape.dimension(axis) instanceof StaticDimension s)) throw new IllegalArgumentException("slice axis " + axis + " at index " + i + " must have a statically known dimension");
            long start = 0, length = 0;
            if (!(step < 0 && s.size() == 0)) {
                start = bound(starts[i], s.size(), step, true);
                long end = bound(ends[i], s.size(), step, false);
                if (step > 0 && start < end) length = Math.addExact(1, Math.subtractExact(Math.subtractExact(end, 1), start) / step);
                else if (step < 0 && start > end) length = Math.subtractExact(1, Math.subtractExact(Math.subtractExact(start, 1), end) / step);
            }
            outStarts.add(length == 0 ? 0 : start);
            lengths.add(length);
            outAxes.add(axis);
            outSteps.add(step);
        }
        return new SliceSpec(outStarts, lengths, outAxes, outSteps);
    }

    /** Normalizes explicit lengths, retaining deferred upper bounds on symbolic extents.
     * <pre>{@code
     * var shape = Shape.of(2, 6);
     * var spec = IndexInference.sliceByLength(shape, new long[]{4}, new long[]{3},
     *         new int[]{1}, new long[]{-2});
     * // Axis 1 selects [4,2,0]; length is 3, not an endpoint.
     * // Resulting slice shape would be [2,3], with unchanged dtype.
     * }</pre>
     * @param shape non-null source shape
     * @param starts non-null non-negative starting coordinates
     * @param lengths non-null non-negative counts of positions, not exclusive endpoints
     * @param axes non-null unique source axes; negative axes count from the end
     * @param steps non-null non-zero signed coordinate increments
     * @return immutable normalized slice; empty selections have start zero
     * @throws IllegalArgumentException if cardinalities, starts, lengths, steps or known bounds are invalid
     * @throws IndexOutOfBoundsException if an axis is outside the source rank
     * @throws ArithmeticException if exact coordinate arithmetic overflows
     */
    public static SliceSpec sliceByLength(Shape shape, long[] starts, long[] lengths, int[] axes, long[] steps) {
        sliceArrays(starts, lengths, axes, steps, "lengths");
        var outStarts = new ArrayList<Long>(starts.length);
        var outLengths = new ArrayList<Long>(starts.length);
        var outAxes = new ArrayList<Integer>(starts.length);
        var outSteps = new ArrayList<Long>(starts.length);
        boolean[] seen = new boolean[shape.rank()];
        for (int i = 0; i < starts.length; i++) {
            int axis = checkedAxis("slice by length", axes[i], shape.rank(), i, seen);
            if (starts[i] < 0) throw new IllegalArgumentException("starts[" + i + "] must be non-negative: " + starts[i]);
            if (lengths[i] < 0) throw new IllegalArgumentException("lengths[" + i + "] must be non-negative: " + lengths[i]);
            if (steps[i] == 0) throw new IllegalArgumentException("steps[" + i + "] must be non-zero: 0");
            if (lengths[i] > 0) {
                long last = Math.addExact(starts[i], Math.multiplyExact(lengths[i] - 1, steps[i]));
                boolean outside = last < 0;
                Object extent = shape.dimension(axis);
                if (shape.dimension(axis) instanceof StaticDimension s) {
                    extent = s.size();
                    outside |= starts[i] >= s.size() || last >= s.size();
                }
                if (outside) throw new IllegalArgumentException("slice by length coordinates at index " + i + " do not fit input extent " + extent + ": start=" + starts[i] + ", length=" + lengths[i] + ", step=" + steps[i]);
            }
            outStarts.add(lengths[i] == 0 ? 0 : starts[i]);
            outLengths.add(lengths[i]);
            outAxes.add(axis);
            outSteps.add(steps[i]);
        }
        return new SliceSpec(outStarts, outLengths, outAxes, outSteps);
    }

    /**
     * Builds a full reverse slice on each selected static axis. For a length-5 axis the coordinates are [4,3,2,1,0], with step -1.
     * <pre>{@code
     * var shape = Shape.of(2, 5);
     * var spec = IndexInference.flip(shape, new int[]{1});
     * // Axis 1: start 4, length 5, step -1; shape stays [2,5].
     * // Only slice metadata is constructed; no dtype or values are changed.
     * }</pre>
     *
     * @param shape non-null source shape
     * @param axes non-null distinct axes to reverse; negative axes count from the end
     * @return normalized reverse-slice metadata, preserving caller axis order
     * @throws IllegalArgumentException if axes repeat or a selected extent is symbolic
     * @throws IndexOutOfBoundsException if an axis is outside the source rank
     */
    public static SliceSpec flip(Shape shape, int[] axes) {
        Objects.requireNonNull(axes, "axes");
        boolean[] seen = new boolean[shape.rank()];
        var starts = new ArrayList<Long>(axes.length);
        var lengths = new ArrayList<Long>(axes.length);
        var normalized = new ArrayList<Integer>(axes.length);
        var steps = new ArrayList<Long>(axes.length);
        for (int i = 0; i < axes.length; i++) {
            int axis = checkedAxis("flip", axes[i], shape.rank(), i, seen);
            if (!(shape.dimension(axis) instanceof StaticDimension s)) throw new IllegalArgumentException("flip axis " + axis + " at index " + i + " must have a statically known dimension");
            starts.add(s.size() == 0 ? 0 : s.size() - 1);
            lengths.add(s.size());
            normalized.add(axis);
            steps.add(-1L);
        }
        return new SliceSpec(starts, lengths, normalized, steps);
    }

    /**
     * Derives slice lengths from the update shape and validates the destination coordinates against the base. Negative starts are normalized only for static base extents; no tensor is modified.
     * <pre>{@code
     * var base = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 6));
     * var update = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
     * var spec = IndexInference.updateSlice(base, update,
     *         new long[]{1}, new int[]{1}, new long[]{2});
     * // Destination columns [1,3]: start 1, length 2, step 2.
     * // Base remains FLOAT32 [2,6]; validation does not modify tensor values.
     * }</pre>
     *
     * @param base non-null descriptor of the destination-shaped base tensor
     * @param update non-null same-dtype, same-rank update descriptor with static selected extents
     * @param starts non-null destination starts paired with axes and steps
     * @param axes non-null distinct destination axes; unselected update dimensions must match the base
     * @param steps non-null non-zero signed destination increments
     * @return normalized destination slice matching the update extent on selected axes
     * @throws IllegalArgumentException if dtypes, ranks, cardinalities or known coordinates are incompatible
     * @throws IndexOutOfBoundsException if an axis is outside the base rank
     * @throws ArithmeticException if exact coordinate arithmetic overflows
     */
    public static SliceSpec updateSlice(TensorDescriptor base, TensorDescriptor update, long[] starts, int[] axes, long[] steps) {
        Objects.requireNonNull(starts, "starts");
        Objects.requireNonNull(axes, "axes");
        Objects.requireNonNull(steps, "steps");
        if (starts.length != axes.length || starts.length != steps.length) throw new IllegalArgumentException("starts, axes, and steps must have matching lengths");
        matchingUpdate(base, update);
        boolean[] seen = new boolean[base.shape().rank()];
        var outStarts = new ArrayList<Long>(starts.length);
        var lengths = new ArrayList<Long>(starts.length);
        var outAxes = new ArrayList<Integer>(starts.length);
        var outSteps = new ArrayList<Long>(starts.length);
        for (int i = 0; i < starts.length; i++) {
            int axis = checkedAxis("slice update", axes[i], base.shape().rank(), i, seen);
            long step = steps[i];
            if (step == 0) throw new IllegalArgumentException("steps[" + i + "] must be non-zero: 0");
            if (!(update.shape().dimension(axis) instanceof StaticDimension s)) throw new IllegalArgumentException("slice update axis " + axis + " at index " + i + " must have a statically known update dimension");
            long length = s.size();
            long start = length == 0 ? 0 : starts[i];
            Dimension baseDimension = base.shape().dimension(axis);
            if (start < 0) {
                if (!(baseDimension instanceof StaticDimension b)) throw new IllegalArgumentException("slice update start " + start + " at index " + i + " cannot be negative for dynamic base axis " + axis);
                start = Math.addExact(start, b.size());
            }
            if (length > 0) {
                long last = Math.addExact(start, Math.multiplyExact(length - 1, step));
                boolean outside = start < 0 || last < 0;
                Object extent = baseDimension;
                if (baseDimension instanceof StaticDimension b) {
                    extent = b.size();
                    outside |= start >= b.size() || last >= b.size();
                }
                if (outside) throw new IllegalArgumentException("slice update coordinates at index " + i + " do not fit base extent " + extent + ": start=" + start + ", length=" + length + ", step=" + step);
            }
            outStarts.add(start);
            lengths.add(length);
            outAxes.add(axis);
            outSteps.add(step);
        }
        return new SliceSpec(outStarts, lengths, outAxes, outSteps);
    }

    private static void sliceArrays(long[] starts, long[] ends, int[] axes, long[] steps, String second) {
        Objects.requireNonNull(starts, "starts");
        Objects.requireNonNull(ends, second);
        Objects.requireNonNull(axes, "axes");
        Objects.requireNonNull(steps, "steps");
        if (starts.length != ends.length || starts.length != axes.length || starts.length != steps.length) throw new IllegalArgumentException("starts, " + second + ", axes, and steps must have matching lengths");
    }

    private static long bound(long raw, long size, long step, boolean start) {
        long value = raw < 0 ? Math.addExact(raw, size) : raw;
        return step > 0 ? Math.min(Math.max(value, 0), size) : Math.min(Math.max(value, start ? 0 : -1), size - 1);
    }
}
