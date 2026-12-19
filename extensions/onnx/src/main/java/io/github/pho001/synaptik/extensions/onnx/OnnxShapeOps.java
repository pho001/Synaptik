package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.graph.specialization.ExtentEquivalence;
import io.github.pho001.synaptik.graph.specialization.ShapeValues;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxShapeOps {
    private OnnxShapeOps() {}

    static boolean takesLiteralInputs(String kind, long opset) {
        if (OnnxReduction.supports(kind)) return OnnxReduction.axesInput(kind, opset);
        return switch (kind) {
            case "Pad" -> opset >= 11;
            case "Squeeze", "Unsqueeze" -> opset >= 13;
            case "Reshape" -> opset >= 5;
            case "Slice" -> opset >= 10;
            case "Split" -> opset == 1 || opset >= 13;
            default -> false;
        };
    }

    static long[] vector(NodeProto node, Map<String, OnnxTensor.Literal> initializers, int maxLength) {
        return vector(node, initializers, 1, maxLength, false);
    }

    static long[] vector(NodeProto node, Map<String, OnnxTensor.Literal> initializers, int input, int maxLength,
                         boolean allowInt32) {
        return vector(node, initializers, input, maxLength, allowInt32, false);
    }

    static long[] vector(NodeProto node, Map<String, OnnxTensor.Literal> initializers, int input, int maxLength,
                         boolean allowInt32, boolean allowScalar) {
        String name = node.getInput(input);
        var literal = initializers.get(name);
        var tensor = literal == null ? null : literal.metadata();
        require(tensor != null && (tensor.getDataType() == OnnxTensor.INT64.number
                        || allowInt32 && tensor.getDataType() == OnnxTensor.INT32.number)
                        && (allowScalar && tensor.getDimsCount() == 0 || tensor.getDimsCount() == 1
                            && tensor.getDims(0) >= 0 && tensor.getDims(0) <= maxLength),
                node.getOpType() + " requires a constant rank-one integer parameter: " + name);
        var result = new long[tensor.getDimsCount() == 0 ? 1 : Math.toIntExact(tensor.getDims(0))];
        var format = OnnxTensor.of(tensor.getDataType());
        var data = ByteBuffer.wrap(literal.data(result.length * format.width)).order(ByteOrder.nativeOrder());
        if (format == OnnxTensor.INT64) data.asLongBuffer().get(result);
        else for (int i = 0; i < result.length; i++) result[i] = data.getInt();
        return result;
    }

    static long[] integers(AttributeProto attribute, String name) {
        require(attribute != null && attribute.getType() == AttributeType.INTS, "Expected an integer list for " + name);
        return attribute.getIntsList().stream().mapToLong(Long::longValue).toArray();
    }

    record Query(boolean size, int start, int end, boolean specialized) implements OnnxGradientRouting.NativePlan {
        Query specializedByForward() {
            return new Query(size, start, end, true);
        }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(evaluate(operands.getFirst()));
        }

        private Tensor evaluate(Tensor input) {
            return size ? RuntimeShapeOps.shape(input).prod() : RuntimeShapeOps.shape(input, start, end);
        }

        Tensor read(String output, Tensor input, Function<TensorProto, Tensor> bind) {
            var shape = input.descriptor().shape();
            if (!shape.isRanked()) return evaluate(input);
            if (size) {
                var count = shape.knownElementCount();
                return count.isPresent() ? bind.apply(literal(output).addInt64Data(count.getAsLong()).build()) : evaluate(input);
            }
            int first = clamp(start, shape.rank());
            int last = Math.max(first, clamp(end, shape.rank()));
            var dimensions = shape.dimensions().subList(first, last);
            if (dimensions.stream().anyMatch(axis -> !(axis instanceof StaticDimension))) return evaluate(input);
            var result = literal(output).addDims(last - first);
            for (var axis : dimensions) result.addInt64Data(((StaticDimension) axis).size());
            return bind.apply(result.build());
        }

        private static TensorProto.Builder literal(String output) {
            return TensorProto.newBuilder().setName(output).setDataType(OnnxTensor.INT64.number);
        }
    }

    static Query query(boolean size, Map<String, AttributeProto> attributes) {
        if (size) return new Query(true, 0, Integer.MAX_VALUE, false);
        int start = Math.clamp(OnnxImport.integerAttribute(attributes.get("start"), 0), Integer.MIN_VALUE, Integer.MAX_VALUE);
        int end = Math.clamp(OnnxImport.integerAttribute(attributes.get("end"), Long.MAX_VALUE), Integer.MIN_VALUE, Integer.MAX_VALUE);
        return new Query(false, start, end, false);
    }

    record Reshape(boolean allowZero, boolean foldedRequest) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(RuntimeShapeOps.reshape(operands.getFirst(), operands.getLast(), allowZero));
        }
    }

    static int clamp(long index, int rank) {
        return Math.clamp(index < 0 ? index + rank : index, 0, rank);
    }

    record LegacySlice(long[] starts, long[] ends, long[] axes) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(read(operands.getFirst(), regions));
        }

        Tensor read(Tensor input, OnnxImport.Regions regions) {
            var shape = input.descriptor().shape();
            if (!shape.isRanked())
                return RuntimeShapeOps.slice(input, OnnxImport.integerVector(starts), OnnxImport.integerVector(ends),
                        axes == null ? null : OnnxImport.integerVector(axes), null,
                        regions.runtimeShape(regions.annotatedRank()));
            checkSliceCount(shape, starts.length, ends.length);
            return descriptorSlice(input, null, null, starts, ends, axes, null, starts.length, null,
                    regions.runtimeExtents());
        }
    }

    static LegacySlice legacySlice(Map<String, AttributeProto> attributes) {
        var axes = attributes.get("axes");
        return new LegacySlice(integers(attributes.get("starts"), "starts"), integers(attributes.get("ends"), "ends"),
                axes == null ? null : integers(axes, "axes"));
    }

    record Slice(boolean descriptorFolded, boolean axesFolded) implements OnnxGradientRouting.NativePlan {
        boolean foldedParameters() { return descriptorFolded || axesFolded; }

        /** These are wire slots, including the optional empty axes slot before steps. */
        boolean foldedParameter(int input) {
            return descriptorFolded && input >= 1 && input <= 4 || axesFolded && input == 3;
        }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var input = operands.getFirst();
            var starts = operands.get(1);
            var ends = operands.get(2);
            var axes = optional(operands, 3);
            var steps = optional(operands, 4);
            var shape = input.descriptor().shape();
            if (!shape.isRanked())
                return List.of(RuntimeShapeOps.slice(input, starts, ends, axes, steps, regions.runtimeShape(-1)));

            var shapeValues = regions.shapeValues();
            int count = sliceCount(starts);
            int endCount = sliceCount(ends);
            var knownAxes = fixedSliceVector(axes, shapeValues);
            if (count >= 0 && endCount >= 0 && (axes == null || knownAxes != null)) {
                checkSliceCount(shape, count, endCount);
                var knownSteps = fixedSliceVector(steps, shapeValues);
                if (steps == null || knownSteps != null) {
                    var result = descriptorSlice(input, starts, ends, shapeValues.constants(starts), shapeValues.constants(ends),
                            knownAxes, knownSteps, count, shapeValues, regions.runtimeExtents());
                    if (result != null) return List.of(result);
                }
            }

            Shape result;
            if (knownAxes == null && (axes != null && count != 0 || count < 0)) {
                result = regions.runtimeShape(shape.rank());
            } else {
                var runtime = regions.runtimeShape(knownAxes == null ? count : knownAxes.length);
                var dimensions = shape.dimensions().toArray(Dimension[]::new);
                for (int i = 0; i < runtime.rank(); i++) {
                    int axis = knownAxes == null ? i : shape.normalizeAxis(Math.toIntExact(knownAxes[i]));
                    require(axis < dimensions.length, "Slice bounds exceed the input rank");
                    dimensions[axis] = runtime.dimension(i);
                }
                result = Shape.ofDimensions(dimensions);
            }
            return List.of(RuntimeShapeOps.slice(input, starts, ends, axes, steps, result));
        }
    }

    private static Tensor optional(List<Tensor> operands, int index) {
        return index < operands.size() ? operands.get(index) : null;
    }

    private static int sliceCount(Tensor vector) {
        var shape = vector.descriptor().shape();
        return shape.isRanked() && shape.rank() == 1 ? Math.toIntExact(shape.dimension(0).staticSize().orElse(-1)) : -1;
    }

    private static long[] fixedSliceVector(Tensor vector, ShapeValues shapeValues) {
        return vector == null || sliceCount(vector) < 0 ? null : shapeValues.constants(vector);
    }

    private static void checkSliceCount(Shape shape, int count, long endCount) {
        require(count <= shape.rank(), "Slice bounds exceed the input rank");
        require(endCount == count, "Slice starts and ends must have the same length");
    }

    static Tensor descriptorSlice(NodeProto node, Tensor input, Map<String, Tensor> values,
                                  Map<String, OnnxTensor.Literal> literals, ShapeValues shapeValues, Set<Dimension> deferred) {
        var shape = input.descriptor().shape();
        if (!shape.isRanked()) return null;
        var startsInput = sliceParameter(node, values, 1);
        var endsInput = sliceParameter(node, values, 2);
        if (!startsInput.descriptor().shape().isFullyStatic() || !endsInput.descriptor().shape().isFullyStatic()) return null;
        var starts = sliceConstants(node, 1, startsInput, literals, shapeValues);
        var ends = sliceConstants(node, 2, endsInput, literals, shapeValues);
        int count = sliceCount(startsInput);
        checkSliceCount(shape, count, endsInput.descriptor().shape().elementCount());
        long[] axes = null;
        if (hasSliceParameter(node, 3)) {
            axes = sliceConstants(node, 3, sliceParameter(node, values, 3), literals, shapeValues);
            if (axes == null) return null;
        }
        long[] steps = null;
        if (hasSliceParameter(node, 4)) {
            steps = sliceConstants(node, 4, sliceParameter(node, values, 4), literals, shapeValues);
            if (steps == null) return null;
        }
        return descriptorSlice(input, startsInput, endsInput, starts, ends, axes, steps, count, shapeValues, deferred);
    }

    private static Tensor descriptorSlice(Tensor input, Tensor startsInput, Tensor endsInput, long[] starts, long[] ends,
                                          long[] rawAxes, long[] rawSteps, int count,
                                          ShapeValues shapeValues, Set<Dimension> deferred) {
        require((rawAxes == null || rawAxes.length == count) && (rawSteps == null || rawSteps.length == count),
                "Slice bounds, axes and steps must have the same length");
        if (count == 0) return input;
        var shape = input.descriptor().shape();
        var axes = new int[count];
        var steps = rawSteps;
        if (steps == null) {
            steps = new long[count];
            Arrays.fill(steps, 1);
        }
        boolean staticAxes = true;
        var seen = new boolean[shape.rank()];
        for (int i = 0; i < count; i++) {
            int axis = axes[i] = rawAxes == null ? i : shape.normalizeAxis(Math.toIntExact(rawAxes[i]));
            require(!seen[axis], "Slice repeats axis " + axis);
            require(steps[i] != 0, "Slice step must be nonzero");
            seen[axis] = true;
            staticAxes &= shape.dimension(axis) instanceof StaticDimension;
        }
        if (staticAxes && starts != null && ends != null) return input.slice(starts, ends, axes, steps);

        var symbolicStarts = starts == null ? shapeValues.integers(startsInput) : null;
        var symbolicEnds = ends == null ? shapeValues.integers(endsInput) : null;
        if ((starts == null && symbolicStarts == null) || (ends == null && symbolicEnds == null)) return null;
        var selected = new ArrayList<Operation.SliceAxis>(count);
        for (int i = 0; i < count; i++) {
            var start = starts == null ? sliceBound(symbolicStarts.get(i)) : new Operation.SliceBound(starts[i], Optional.empty());
            var end = ends == null ? sliceBound(symbolicEnds.get(i)) : new Operation.SliceBound(ends[i], Optional.empty());
            if (start == null || end == null || !start.extent().stream().allMatch(axis -> boundDerivable(axis, shape))
                    || !end.extent().stream().allMatch(axis -> boundDerivable(axis, shape))) return null;
            selected.add(new Operation.SliceAxis(axes[i], steps[i], start, end));
        }
        var result = RuntimeShapeOps.descriptorSlice(input, selected, startsInput, endsInput);
        for (var selection : selected) {
            var dimension = result.descriptor().shape().dimension(selection.axis());
            if (dimension instanceof ExpressionDimension expression
                    && expression.expression() instanceof DimensionExpression.Unknown
                    && dimension != shape.dimension(selection.axis())) deferred.add(dimension);
        }
        return result;
    }

    private static boolean hasSliceParameter(NodeProto node, int i) {
        return node.getInputCount() > i && !node.getInput(i).isEmpty();
    }

    private static Tensor sliceParameter(NodeProto node, Map<String, Tensor> values, int i) {
        String name = node.getInput(i);
        var value = values.get(name);
        require(value != null, "Undefined Slice parameter: " + name);
        var descriptor = value.descriptor();
        var shape = descriptor.shape();
        require(descriptor.dataType() == DataType.INT32 || descriptor.dataType() == DataType.INT64,
                "Slice parameters must be INT32 or INT64 vectors");
        require(shape.rank() == 1, "Slice parameters must be vectors");
        return value;
    }

    private static long[] sliceConstants(NodeProto node, int i, Tensor input, Map<String, OnnxTensor.Literal> literals,
                                         ShapeValues shapeValues) {
        return literals.containsKey(node.getInput(i))
                ? vector(node, literals, i, 32, true) : shapeValues.constants(input);
    }

    static boolean boundDerivable(Dimension extent, Shape source) {
        // An anonymous extent can be read from the source's actual shape, but a
        // shape vector captured from another region is not a descriptor binding here.
        return ExtentEquivalence.descriptorDerivable(extent,
                axis -> axis instanceof DynamicDimension || source.isRanked() && source.dimensions().contains(axis), Set.of());
    }

    private static Operation.SliceBound sliceBound(ShapeValues.IntegerScalar value) {
        var dimension = value.symbolic();
        if (dimension instanceof ExpressionDimension expression
                && expression.expression() instanceof DimensionExpression.LinearCombination linear && linear.offset() < 0) {
            // A raw bound can be negative, unlike an extent. Keep the signed offset outside the dimension.
            Dimension base = new StaticDimension(0);
            for (var term : linear.coefficients().entrySet()) {
                if (DimensionExpressions.minimum(term.getKey()) < 0) return null;
                base = DimensionExpressions.add(base, DimensionExpressions.multiply(term.getKey(), term.getValue()));
            }
            return new Operation.SliceBound(linear.offset(), Optional.of(base));
        }
        return new Operation.SliceBound(value.literal(), Optional.ofNullable(dimension));
    }

    static Split split(NodeProto node, Tensor input, Tensor lengthsInput, Map<String, AttributeProto> attributes,
                       Map<String, OnnxTensor.Literal> literals, long opset) {
        int axis = Math.toIntExact(OnnxImport.integerAttribute(attributes.get("axis"), 0));
        int count = node.getOutputCount();
        long[] lengths = null;
        var numOutputs = attributes.get("num_outputs");
        if (lengthsInput != null) {
            require(numOutputs == null && !attributes.containsKey("split"), "Split lengths and output count are mutually exclusive");
            if (literals.containsKey(node.getInput(1))) {
                lengths = opset == 1
                        ? legacySplitLengths(literals.get(node.getInput(1)), input.descriptor().dataType(), count)
                        : vector(node, literals, count);
            }
        } else if (attributes.containsKey("split")) {
            lengths = integers(attributes.get("split"), "split");
        } else {
            require(opset < 18 || numOutputs != null && OnnxImport.integerAttribute(numOutputs, 0) == count,
                    "Split needs num_outputs matching its output count");
        }
        return new Split(axis, count, opset, lengths, lengthsInput != null);
    }

    record Split(int rawAxis, int count, long opset, long[] fixedLengths, boolean namedLengths)
            implements OnnxGradientRouting.NativePlan {
        boolean foldedLengths() { return namedLengths && fixedLengths != null; }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var sizes = optional(operands, 1);
            var lengths = sizes == null ? fixedLengths : opset == 1
                    ? legacyLengths(operands.getFirst(), regions.inputLiteral(1)) : regions.shapeValues().constants(sizes);
            return apply(operands.getFirst(), sizes, lengths, regions::runtimeExtent);
        }

        private long[] legacyLengths(Tensor input, OnnxTensor.Literal literal) {
            return literal == null ? null : legacySplitLengths(literal, input.descriptor().dataType(), count);
        }

        List<Tensor> read(Tensor input, Tensor sizes, OnnxImport.Regions regions) {
            return apply(input, sizes, fixedLengths, regions::runtimeExtent);
        }

        private List<Tensor> apply(Tensor input, Tensor lengthsInput, long[] lengths, Supplier<Dimension> runtimeExtent) {
            var shape = input.descriptor().shape();
            require(shape.isRanked() || rawAxis >= -32 && rawAxis < 32, "Split axis outside supported ranks");
            int axis = shape.isRanked() ? shape.normalizeAxis(rawAxis) : rawAxis;
            var fixed = shape.isRanked() ? shape.dimension(axis).staticSize() : OptionalLong.empty();
            if (lengths != null)
                require(lengths.length == count && Arrays.stream(lengths).allMatch(size -> size >= 0),
                        "Split needs one nonnegative length per output");
            if (shape.isRanked() && fixed.isEmpty() && count == 1 && lengths != null
                    && axis == shape.rank() - 1 && input.descriptor().dataType().isIntegral())
                return List.of(new TensorProducer(new IndexOperation.TupleWidth(lengths[0]), List.of(input)).output(0));
            if (fixed.isEmpty() || lengthsInput != null && lengths == null)
                return runtimeSplit(input, axis, count, lengthsInput, lengths, opset, runtimeExtent);
            long extent = fixed.getAsLong();
            if (lengths == null) {
                require(opset >= 18 || extent % count == 0, "Split needs equally sized parts or explicit lengths");
                lengths = new long[count];
                long chunk = Math.ceilDiv(extent, count);
                long remaining = extent;
                for (int part = 0; part < count; part++) {
                    lengths[part] = Math.min(remaining, chunk);
                    remaining -= lengths[part];
                }
            }
            var outputs = new ArrayList<Tensor>(count);
            long offset = 0;
            for (long length : lengths) {
                long end = Math.addExact(offset, length);
                require(end <= extent, "Split lengths must fit the source extent");
                outputs.add(input.sliceAxis(axis, offset, end));
                offset = end;
            }
            require(offset == extent, "Split lengths must sum to the source extent");
            return outputs;
        }
    }

    private static List<Tensor> runtimeSplit(Tensor input, int axis, int count, Tensor sizes, long[] literal, long opset,
                                             Supplier<Dimension> runtimeExtent) {
        var shape = input.descriptor().shape();
        var axisExtent = shape.isRanked() ? shape.dimension(axis).staticSize() : OptionalLong.empty();
        var extent = axisExtent.isPresent() ? Tensor.scalar(ScalarValue.int64(axisExtent.getAsLong()))
                : RuntimeShapeOps.shape(input, axis, axis == -1 ? Integer.MAX_VALUE : axis + 1).reshape(Shape.scalar());
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var bad = Tensor.scalar(ScalarValue.bool(false));
        Tensor chunk = null;
        if (literal != null) {
            long sum = 0;
            for (long width : literal) sum = Math.addExact(sum, width);
            bad = extent.equalTo(Tensor.scalar(ScalarValue.int64(sum))).logicalNot();
        } else if (sizes != null) {
            var descriptor = sizes.descriptor();
            var dtype = descriptor.dataType();
            require(descriptor.shape().equals(Shape.of(count))
                            && (opset == 1 ? dtype == input.descriptor().dataType() && dtype.isFloating() : dtype == DataType.INT64),
                    "Split lengths must be a vector with one entry per output");
            if (opset == 1) {
                var ints = sizes.cast(DataType.INT64);
                bad = sizes.equalTo(ints.cast(dtype)).logicalNot().any(0);
                sizes = ints;
            }
            var outside = sizes.lessThan(zero).logicalOr(sizes.greaterThan(extent)).any(0);
            // Sum only in-range sizes so a hostile length cannot wrap the check.
            sizes = sizes.maximum(zero).minimum(extent);
            bad = bad.logicalOr(outside).logicalOr(sizes.sum(0).equalTo(extent).logicalNot());
        } else {
            var divisor = Tensor.scalar(ScalarValue.int64(count));
            chunk = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(count), List.of(extent)).output(0);
            var remainder = extent.sub(chunk.mul(divisor));
            if (opset >= 18) chunk = chunk.add(remainder.greaterThan(zero).cast(DataType.INT64));
            else bad = remainder.equalTo(zero).logicalNot();
        }
        // Every part depends on the shared check, even when the other results are unused.
        var start = Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(bad.cast(DataType.INT64), 0).expandDims(0);
        var axes = Tensor.full(Shape.of(1), ScalarValue.int64(axis));
        var dims = shape.isRanked() ? shape.dimensions().toArray(Dimension[]::new) : null;
        var outputs = new ArrayList<Tensor>(count);
        for (int part = 0; part < count; part++) {
            var width = literal != null ? Tensor.scalar(ScalarValue.int64(literal[part]))
                    : sizes != null ? sizes.sliceAxis(0, part, part + 1) : chunk;
            var end = start.add(width);
            if (opset >= 18 && sizes == null && literal == null) end = end.minimum(extent);
            if (dims != null) dims[axis] = runtimeExtent.get();
            var target = dims == null ? Shape.unranked() : Shape.ofDimensions(dims);
            outputs.add(RuntimeShapeOps.slice(input, start, end, axes, null, target));
            start = end;
        }
        return outputs;
    }

    private static long[] legacySplitLengths(OnnxTensor.Literal literal, DataType type, int count) {
        var format = OnnxTensor.of(type);
        var tensor = literal.metadata();
        require(type.isFloating() && type != DataType.BFLOAT16 && tensor.getDataType() == format.number
                        && tensor.getDimsCount() == 1 && tensor.getDims(0) == count,
                "Split@1 lengths input must be a constant vector of the data dtype with one entry per output");
        var bytes = ByteBuffer.wrap(literal.data(count * format.width)).order(ByteOrder.nativeOrder());
        var lengths = new long[count];
        for (int part = 0; part < count; part++) {
            double value = switch (type) {
                case FLOAT16 -> Float.float16ToFloat(bytes.getShort());
                case FLOAT32 -> bytes.getFloat();
                case FLOAT64 -> bytes.getDouble();
                default -> throw new IllegalArgumentException("Unsupported Split@1 type " + type);
            };
            require(value >= 0 && value < 0x1.0p63 && value == (long) value, "Split@1 lengths must be nonnegative integers");
            lengths[part] = (long) value;
        }
        return lengths;
    }

    record Singleton(boolean squeeze, long opset, long[] attributeAxes, boolean foldedAxes)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var axes = optional(operands, 1);
            long[] fixed = null;
            if (axes != null) {
                var descriptor = axes.descriptor();
                var shape = descriptor.shape();
                if (descriptor.dataType() == DataType.INT64 && shape.isRanked()
                        && (shape.rank() == 1 || !squeeze && shape.rank() == 0)) {
                    // A named literal remains an operand: use facts about this invocation, never its original bytes.
                    fixed = regions.shapeValues().constants(axes);
                }
            }
            return List.of(read(operands.getFirst(), axes, fixed, regions));
        }

        Tensor read(Tensor input, Tensor axes, long[] literal, OnnxImport.Regions regions) {
            String kind = squeeze ? "Squeeze" : "Unsqueeze";
            if (opset >= 13 && !squeeze) require(axes != null, "Unsqueeze requires axes");
            var data = input.descriptor().shape();
            var transform = squeeze ? Operation.ShapeTransform.SQUEEZE : Operation.ShapeTransform.UNSQUEEZE;
            if (axes != null && literal == null) {
                var axesShape = axes.descriptor().shape();
                if (!squeeze && axesShape.isRanked() && axesShape.rank() == 0) axes = axes.expandDims(0);
                var descriptor = axes.descriptor();
                axesShape = descriptor.shape();
                require(descriptor.dataType() == DataType.INT64 && (!axesShape.isRanked() || axesShape.rank() == 1),
                        "Expected an INT64 shape vector");
                int count = sliceCount(axes);
                require(count <= 32, "Shape vector cannot have more than 32 entries");
                int rank = data.isRanked() && count >= 0 ? data.rank() + (squeeze ? -count : count) : regions.annotatedRank();
                require(rank >= 0 || !data.isRanked() || count < 0, kind + " has more axes than dimensions");
                return runtimeTransform(input, axes, transform, rank, regions);
            }

            var fixed = axes == null ? attributeAxes : literal;
            if (squeeze && (fixed == null || opset < 13 && fixed.length == 0)) {
                var implicit = data.isRanked() ? knownSingletonAxes(data) : null;
                return implicit != null ? singletons(input, implicit, true)
                        : runtimeTransform(input, null, Operation.ShapeTransform.SQUEEZE_ALL, regions.annotatedRank(), regions);
            }
            require(fixed != null, "Unsqueeze requires axes");
            if (!data.isRanked())
                return runtimeTransform(input, OnnxImport.integerVector(fixed), transform, regions.annotatedRank(), regions);
            if (squeeze) {
                var selected = new boolean[data.rank()];
                boolean symbolic = false;
                for (long index : fixed) {
                    int axis = data.normalizeAxis(Math.toIntExact(index));
                    var size = data.dimension(axis).staticSize();
                    require(!selected[axis] && size.orElse(1) == 1,
                            "Invalid, duplicate or non-singleton Squeeze axis: " + index);
                    selected[axis] = true;
                    symbolic |= size.isEmpty();
                }
                if (symbolic) {
                    var bound = TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number).addDims(fixed.length);
                    for (long axis : fixed) bound.addInt64Data(axis);
                    return runtimeTransform(input, regions.bind(bound.build()), transform, data.rank() - fixed.length, regions);
                }
            }
            return singletons(input, fixed, squeeze);
        }
    }

    static Singleton singleton(boolean squeeze, long opset, Map<String, AttributeProto> attributes, boolean foldedAxes) {
        var legacy = attributes.get("axes");
        long[] axes = legacy == null ? null : integers(legacy, "axes");
        if (axes != null && opset < 11)
            for (long axis : axes)
                require(axis >= 0, (squeeze ? "Squeeze" : "Unsqueeze") + " with negative axes requires opset 11");
        return new Singleton(squeeze, opset, axes, foldedAxes);
    }

    private static Tensor runtimeTransform(Tensor input, Tensor axes, Operation.ShapeTransform kind, int rank,
                                           OnnxImport.Regions regions) {
        return new TensorProducer(new Operation.ShapeTransformFrom(regions.runtimeShape(rank), kind),
                axes == null ? List.of(input) : List.of(input, axes)).output(0);
    }

    private static long[] knownSingletonAxes(Shape shape) {
        var axes = new long[shape.rank()];
        int length = 0;
        for (int i = 0; i < shape.rank(); i++) {
            var dimension = shape.dimension(i);
            if (dimension instanceof StaticDimension fixed) {
                if (fixed.size() == 1) axes[length++] = i;
            } else if (DimensionExpressions.minimum(dimension) <= 1) return null;
        }
        return Arrays.copyOf(axes, length);
    }

    private static Tensor singletons(Tensor input, long[] axes, boolean squeeze) {
        var shape = input.descriptor().shape();
        require(axes != null, "Explicit singleton axes are required");
        int rank = shape.rank() + (squeeze ? 0 : axes.length);
        require(rank <= 32, "Rank after Unsqueeze exceeds 32");
        var indices = new boolean[rank];
        for (long axis : axes) {
            long index = axis < 0 ? axis + rank : axis;
            require(index >= 0 && index < rank && !indices[(int) index], "Invalid or duplicate singleton axis: " + axis);
            indices[(int) index] = true;
        }
        if (squeeze) {
            for (int i = rank - 1; i >= 0; i--) if (indices[i]) input = input.squeeze(i);
        } else {
            for (int i = 0; i < rank; i++) if (indices[i]) input = input.expandDims(i);
        }
        return axes.length == 0 ? input.contiguous() : input;
    }

    record LegacyReshape(long[] sizes) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(read(operands.getFirst(), regions));
        }

        Tensor read(Tensor input, OnnxImport.Regions regions) {
            return input.descriptor().shape().isRanked() ? reshape(input, sizes, 0)
                    : RuntimeShapeOps.reshape(input, OnnxImport.integerVector(sizes), false, regions.runtimeShape(sizes.length));
        }
    }

    record Flatten(int axis) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(RuntimeShapeOps.flatten(operands.getFirst(), axis));
        }
    }

    record Transpose(int[] axes) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(read(operands.getFirst()));
        }

        Tensor read(Tensor input) {
            var shape = input.descriptor().shape();
            if (!shape.isRanked()) {
                var order = axes == null ? List.of(Integer.MIN_VALUE) : Arrays.stream(axes).boxed().toList();
                return new TensorProducer(new IndexOperation.Permute(order), List.of(input)).output(0);
            }
            int rank = shape.rank();
            if (axes != null) {
                require(axes.length == rank, "Invalid Transpose perm");
                return input.permute(axes);
            }
            var reverse = new int[rank];
            for (int i = 0; i < rank; i++) reverse[i] = rank - 1 - i;
            return input.permute(reverse);
        }
    }

    static Transpose transpose(AttributeProto perm) {
        if (perm == null) return new Transpose(null);
        int size = perm.getIntsCount();
        require(perm.getType() == AttributeType.INTS && size <= 32, "Invalid Transpose perm");
        var axes = new int[size];
        var seen = new boolean[size];
        for (int i = 0; i < size; i++) {
            long axis = perm.getInts(i);
            require(axis >= 0 && axis < size && !seen[(int) axis], "Invalid Transpose permutation: " + axis);
            axes[i] = (int) axis;
            seen[(int) axis] = true;
        }
        return new Transpose(axes);
    }

    static Tensor reshape(Tensor input, long[] sizes, long allowZero) {
        var requested = new Dimension[sizes.length];
        for (int i = 0; i < sizes.length; i++) {
            require(sizes[i] >= -1, "Invalid Reshape extent: " + sizes[i]);
            if (sizes[i] != -1) requested[i] = new StaticDimension(sizes[i]);
        }
        return reshape(input, requested, allowZero);
    }

    static Tensor reshape(Tensor input, Dimension[] requested, long allowZero) {
        require(allowZero == 0 || allowZero == 1, "Invalid Reshape allowzero");
        return RuntimeShapeOps.descriptorReshape(input, requested, allowZero == 1);
    }

    static Dimension elementCount(Shape shape) {
        return RuntimeShapeOps.elementCount(shape);
    }

    static Tensor flatten(Tensor input, long axis, long opset) {
        return RuntimeShapeOps.flatten(input, flattenAxis(axis, opset));
    }

    static int flattenAxis(long axis, long opset) {
        require(axis >= 0 || opset >= 11, "Negative Flatten axis requires opset 11");
        return Math.toIntExact(axis);
    }
}
