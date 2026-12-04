package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Supplier;

/** Fixed member routing for differentiating runtime splits. Only the source tensor's lanes receive cotangents. */
public final class SplitSequenceAdjoints {
    private SplitSequenceAdjoints() {}

    /** Member-major lanes, lane prefix offsets, concatenated member shapes, and shape prefix offsets. */
    public record Packed(Tensor data, Tensor offsets, Tensor dimensions, Tensor shapeOffsets) {}

    /**
     * Splits row-major lane addresses at the supplied point, using the same validation and layout
     * as the ordinary structured split. The last instruction publishes the address sequence.
     */
    public static List<Step> addresses(Port source, Optional<Port> sizes, int axis, boolean keepDimensions,
                                       Supplier<String> name) {
        var lanes = StructuredOps.kernel(List.of(source), List.of(name.get()), inputs -> {
            var data = inputs.getFirst();
            var shape = data.descriptor().shape();
            if (shape.isFullyStatic()) return List.of(Tensor.iota(Shape.of(shape.elementCount()), 0, DataType.INT64).reshape(shape));
            return List.of(RuntimeShapeOps.reshape(RuntimeShapeOps.iota(RuntimeAutograd.elements(data)),
                    RuntimeShapeOps.shape(data), true, data.descriptor().shape()));
        });
        return List.of(lanes, StructuredOps.split(name.get(), lanes.outputs().getFirst(), sizes, axis, keepDimensions));
    }

    /** Original dense source and native steps publishing its ordered lane addresses at the evaluation point. */
    public record AddressProjection(String source, List<Step> steps) {
        /** Copies the ordered region steps. */
        public AddressProjection { steps = List.copyOf(steps); }
    }

    /**
     * Shadows a split, any intervening erasures, and a final selection or concatenation with lane
     * addresses. Definition lookup stops at lexical inputs or replacement cuts. Only a matched
     * projection resolves its operands at the evaluation point; erased members are not projected.
     */
    public static Optional<AddressProjection> projectAddresses(Builtin projection, Function<String, Step> definition,
            Function<Set<String>, Map<String, Port>> evaluationPoint, Supplier<String> names) {
        boolean select = projection.kind() == Kind.SEQUENCE_AT;
        if (!select && projection.kind() != Kind.CONCAT_FROM_SEQUENCE
                || !(projection.outputs().getFirst().type() instanceof ValueType.Tensor result)
                || result.descriptor().hasLogicalFormat() || !result.descriptor().dataType().isFloating())
            return Optional.empty();
        var erasures = new ArrayList<Builtin>();
        String sequence = projection.inputs().getFirst();
        for (;;) {
            var step = definition.apply(sequence);
            if (step instanceof Annotated annotated) step = annotated.operation();
            if (!(step instanceof Builtin builtin)) return Optional.empty();
            switch (builtin.kind()) {
                case IDENTITY -> { }
                case SEQUENCE_ERASE -> erasures.add(builtin);
                case SPLIT_TO_SEQUENCE -> {
                    var operands = new LinkedHashSet<>(builtin.inputs());
                    var position = indexOperand(projection);
                    position.ifPresent(operands::add);
                    for (var erase : erasures) indexOperand(erase).ifPresent(operands::add);
                    var actuals = evaluationPoint.apply(operands);
                    var source = builtin.inputs().getFirst();
                    var steps = new ArrayList<>(addresses(actuals.get(source), indexOperand(builtin).map(actuals::get),
                            builtin.axis(), builtin.flag(), names));
                    var addresses = steps.getLast().outputs().getFirst();
                    for (var erase : erasures.reversed()) {
                        var erased = StructuredOps.sequenceErase(names.get(), addresses, indexOperand(erase).map(actuals::get));
                        steps.add(erased);
                        addresses = erased.outputs().getFirst();
                    }
                    steps.add(select
                            ? StructuredOps.sequenceAt(names.get(), addresses, actuals.get(position.orElseThrow()))
                            : StructuredOps.concatenate(names.get(), addresses, projection.axis(), projection.flag()));
                    return Optional.of(new AddressProjection(source, steps));
                }
                default -> { return Optional.empty(); }
            }
            sequence = builtin.inputs().getFirst();
        }
    }

    private static Optional<String> indexOperand(Builtin operation) {
        return operation.inputs().size() < 2 ? Optional.empty() : Optional.of(operation.inputs().get(1));
    }

    /**
     * Describes the same operation as a dense tensor fragment, for use inside closed tensor regions.
     * Both offset vectors start with zero and have one end offset per member, including empty members.
     * A supplied scalar width is positive and may leave a short last member; a width vector must
     * partition the whole axis. The split axis can only be removed when sizes are omitted.
     */
    public static Packed pack(Tensor source, Optional<Tensor> sizes, int axis, boolean keepDimensions) {
        var shape = source.descriptor().shape();
        if (sizes.isEmpty() && shape.isFullyStatic()) return staticUnits(source, shape, shape.normalizeAxis(axis), keepDimensions);
        var dimensions = RuntimeShapeOps.shape(source);
        var rank = RuntimeAutograd.elements(dimensions);
        Tensor axisCheck = integer(0);
        Tensor selected;
        boolean alreadyPacked = false;
        if (shape.isRanked()) {
            int normalized = shape.normalizeAxis(axis);
            selected = integer(normalized);
            alreadyPacked = shape.dimensions().subList(0, normalized).stream()
                    .allMatch(dim -> dim.staticSize().orElse(-1) == 1);
        } else {
            selected = axis < 0 ? rank.add(integer(axis)) : integer(axis);
            axisCheck = checkedZero(selected.lessThan(integer(0)).logicalOr(selected.greaterOrEqual(rank)));
            selected = selected.add(axisCheck);
        }
        var extent = dimensions.gather(selected, 0);
        var widths = sizes.isEmpty() ? units(extent) : widths(extent, sizes.orElseThrow());
        var check = axisCheck.add(widths.check());
        var count = RuntimeAutograd.elements(widths.values()).add(check);
        var total = RuntimeAutograd.elements(source).add(check);
        var prefix = slice(dimensions, integer(0), selected);
        var suffix = slice(dimensions, selected.add(integer(1)), rank);
        var inner = suffix.prod();
        var outer = alreadyPacked ? null : prefix.prod();
        var area = alreadyPacked ? inner : outer.mul(inner);
        var offsets = widths.boundaries().add(check).mul(area);
        var lanes = flat(source, total);
        if (!alreadyPacked && sizes.isEmpty()) {
            // Unit members are just a transpose from row, axis, inner to axis, row, inner.
            var grid = RuntimeShapeOps.reshape(lanes, Tensor.stack(0, outer, extent, inner), true);
            lanes = flat(grid.permute(1, 0, 2), total);
        } else if (!alreadyPacked) lanes = permute(lanes, widths, offsets, extent, inner, total, count);
        else if (sizes.isPresent()) {
            // A reshape pullback does not depend on the discarded result shape. Retain the
            // width check even if the caller requests only this otherwise identity adjoint.
            lanes = Tensor.where(check.equalTo(integer(0)), lanes,
                    PackedSequenceOps.filledLane(source.descriptor(), Shape.scalar()));
        }

        boolean squeeze = sizes.isEmpty() && !keepDimensions;
        Tensor memberShapes;
        if (squeeze) {
            var row = Tensor.concat(0, prefix, suffix).expandDims(0);
            memberShapes = row.add(RuntimeShapeOps.full(count.expandDims(0), ScalarValue.int64(0)).expandDims(1));
        } else {
            var replace = RuntimeShapeOps.iota(rank).equalTo(selected).expandDims(0);
            memberShapes = Tensor.where(replace, widths.values().expandDims(1), dimensions.expandDims(0));
        }
        var memberRank = squeeze ? rank.sub(integer(1)) : rank;
        return new Packed(lanes, offsets, flat(memberShapes, count.mul(memberRank)),
                RuntimeShapeOps.iota(count.add(integer(1))).mul(memberRank));
    }

    static Tensor memberCount(Tensor source, Optional<Tensor> sizes, int axis) {
        var extent = RuntimeShapeOps.extent(source, axis);
        if (sizes.isEmpty()) return extent;
        var layout = widths(extent, sizes.orElseThrow());
        return RuntimeAutograd.elements(layout.values()).add(layout.check());
    }

    private static Packed staticUnits(Tensor source, Shape shape, int axis, boolean keepDimensions) {
        long[] dimensions = shape.toLongArray();
        long extent = dimensions[axis], total = shape.elementCount();
        int memberRank = dimensions.length - (keepDimensions ? 0 : 1);
        Tensor data = source.reshape(total);
        if (total != 0 && axis > 0 && extent > 1) {
            long outer = 1;
            for (int i = 0; i < axis; i++) outer = Math.multiplyExact(outer, dimensions[i]);
            if (outer > 1) data = source.reshape(outer, extent, total / extent / outer).permute(1, 0, 2).reshape(total);
        }
        var shapeVector = Tensor.full(Shape.of(0), ScalarValue.int64(0));
        if (extent != 0 && memberRank != 0) {
            var axes = new Tensor[memberRank];
            for (int i = 0, at = 0; i < dimensions.length; i++) {
                if (i == axis && !keepDimensions) continue;
                axes[at++] = integer(i == axis ? 1 : dimensions[i]);
            }
            var row = Tensor.stack(0, axes).expandDims(0);
            var zeros = Tensor.full(Shape.of(extent, 1), ScalarValue.int64(0));
            shapeVector = row.add(zeros).reshape(Math.multiplyExact(extent, memberRank));
        }
        var positions = Tensor.iota(Shape.of(Math.addExact(extent, 1)), 0, DataType.INT64);
        return new Packed(data, positions.mul(ScalarValue.int64(extent == 0 ? 0 : total / extent)),
                shapeVector, positions.mul(ScalarValue.int64(memberRank)));
    }

    private record Widths(Tensor values, Tensor boundaries, Tensor check) {}

    private static Widths units(Tensor extent) {
        return new Widths(RuntimeShapeOps.full(extent.expandDims(0), ScalarValue.int64(1)),
                RuntimeShapeOps.iota(extent.add(integer(1))), integer(0));
    }

    private static Widths widths(Tensor extent, Tensor sizes) {
        var descriptor = sizes.descriptor();
        if (descriptor.hasLogicalFormat() || descriptor.dataType() != DataType.INT32 && descriptor.dataType() != DataType.INT64)
            throw new IllegalArgumentException("Split sizes must be INT32 or INT64");
        var wide = descriptor.dataType() == DataType.INT64 ? sizes : sizes.cast(DataType.INT64);
        var shape = descriptor.shape();
        if (shape.isRanked()) return switch (shape.rank()) {
            case 0 -> uniform(extent, wide);
            case 1 -> explicit(extent, wide);
            default -> throw new IllegalArgumentException("Split sizes must be scalar or rank one");
        };
        var scalarFormals = List.of(Tensor.input(extent.descriptor()), Tensor.input(wide.descriptor()));
        var vectorFormals = List.of(Tensor.input(extent.descriptor()), Tensor.input(wide.descriptor()));
        var spec = vectorFormals.getLast();
        var rank = RuntimeAutograd.elements(RuntimeShapeOps.shape(spec));
        var regular = uniform(scalarFormals.getFirst(), RuntimeShapeOps.reshape(scalarFormals.getLast(),
                Tensor.full(Shape.of(0), ScalarValue.int64(0)), true));
        var vector = explicit(vectorFormals.getFirst(),
                flat(spec, RuntimeAutograd.elements(spec).add(checkedZero(rank.notEqualTo(integer(1))))));
        var dispatch = RuntimeControlOps.conditional(RuntimeAutograd.elements(RuntimeShapeOps.shape(wide)).equalTo(integer(0)),
                List.of(extent, wide), FunctionBody.recomputing(scalarFormals, fields(regular)),
                FunctionBody.recomputing(vectorFormals, fields(vector)));
        return new Widths(dispatch.getFirst(), dispatch.get(1), dispatch.getLast());
    }

    private static List<Tensor> fields(Widths widths) { return List.of(widths.values(), widths.boundaries(), widths.check()); }

    private static Widths uniform(Tensor extent, Tensor width) {
        var check = checkedZero(width.lessOrEqual(integer(0)));
        var positive = width.add(check);
        var quotient = divide(extent, positive);
        var remainder = extent.sub(quotient.mul(positive));
        var count = quotient.add(remainder.notEqualTo(integer(0)).cast(DataType.INT64));
        var starts = RuntimeShapeOps.iota(count).mul(positive);
        return new Widths(extent.sub(starts).minimum(positive), Tensor.concat(0, starts, extent.expandDims(0)), check);
    }

    private static Widths explicit(Tensor extent, Tensor widths) {
        var ends = widths.cumSum(0);
        var boundaries = Tensor.concat(0, integer(0).expandDims(0), ends);
        var end = boundaries.gather(RuntimeAutograd.elements(widths), 0);
        // A first overflow of nonnegative signed widths makes its prefix negative. Checking
        // every prefix detects overflow even if a later wrap would recover the final sum.
        var invalid = widths.lessThan(integer(0)).logicalOr(ends.lessThan(integer(0)))
                .logicalOr(ends.greaterThan(extent)).any().logicalOr(end.notEqualTo(extent));
        var check = checkedZero(invalid);
        return new Widths(widths.add(check), boundaries, check);
    }

    private static Tensor permute(Tensor lanes, Widths widths, Tensor offsets, Tensor extent, Tensor inner,
                                  Tensor total, Tensor count) {
        // Count the member starts at each packed lane. Duplicate starts skip empty members;
        // the extra sentinel receives every trailing empty member, even for an empty input.
        var starts = slice(offsets, integer(0), count);
        var flags = RuntimeShapeOps.full(total.add(integer(1)).expandDims(0), ScalarValue.int64(0))
                .scatterNd(starts.expandDims(1), RuntimeShapeOps.full(count.expandDims(0), ScalarValue.int64(1)), ScatterReduction.ADD);
        var member = slice(flags, integer(0), total).cumSum(0).sub(integer(1));
        var local = RuntimeShapeOps.iota(total).sub(starts.gather(member, 0));
        var stride = widths.values().gather(member, 0).mul(inner);
        var row = divide(local, stride);
        var withinRow = local.sub(row.mul(stride));
        var first = widths.boundaries().gather(member, 0).mul(inner);
        var source = row.mul(extent.mul(inner)).add(first).add(withinRow);
        return lanes.gatherNd(source.expandDims(1));
    }

    private static Tensor flat(Tensor tensor, Tensor length) { return RuntimeShapeOps.reshape(tensor, length.expandDims(0), true); }
    private static Tensor slice(Tensor tensor, Tensor start, Tensor end) {
        return RuntimeShapeOps.slice(tensor, start.expandDims(0), end.expandDims(0), null, null);
    }
    private static Tensor divide(Tensor a, Tensor b) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(a, b)).output(0);
    }
    private static Tensor checkedZero(Tensor invalid) {
        return Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(invalid.cast(DataType.INT64), 0);
    }
    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
