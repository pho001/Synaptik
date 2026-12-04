package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.PackedSequenceOps;
import io.github.pho001.synaptik.artifact.SequenceAdjoints;
import io.github.pho001.synaptik.artifact.SplitSequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints.DenseRow;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.OnnxImport.NativeInvocation;
import io.github.pho001.synaptik.extensions.onnx.OnnxImport.RepeatKernel;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import java.util.function.Function;

/** Dense sequence storage and operations for structured Gradient replay. */
final class OnnxPackedSequenceOps {
    private OnnxPackedSequenceOps() {}

    // Offsets and shapeOffsets both contain the initial zero and one end offset per member.
    record Packed(ValueType.Tensor element, String data, String offsets, String dimensions, String shapeOffsets) {
        List<String> names() { return List.of(data, offsets, dimensions, shapeOffsets); }
    }

    record SplitSpec(int axis, boolean keepDimensions) {}

    sealed interface MapBody permits TypedRow, ScheduledRow {}

    record ScheduledRow(RepeatKernel row) implements MapBody {}

    record TypedRow(DenseRow row, boolean stochastic, List<String> state) implements MapBody {
        List<String> captures() {
            return java.util.stream.Stream.concat(row.captures().stream(), state.stream()).toList();
        }
    }

    static List<Tensor> lowerMap(MapBody region, List<TensorDescriptor> members, int invariantCount,
                                 List<Tensor> operands, OnnxImport.Regions decoder, GraphRngState start,
                                 Consumer<PackedSequenceOps.RandomMap> random) {
        int fieldsEnd = members.size() * 4;
        var sequences = new ArrayList<SplitSequenceAdjoints.Packed>(members.size());
        for (int i = 0; i < fieldsEnd; i += 4) sequences.add(Code.fields(operands, i));
        int capturesStart = fieldsEnd + invariantCount;
        List<Tensor> shared;
        FunctionBody row;
        if (region instanceof TypedRow typed) {
            if (typed.stochastic() != (start != null))
                throw new IllegalArgumentException("Typed SequenceMap cursor ABI does not match its replay");
            shared = operands.subList(fieldsEnd, operands.size());
            row = StructuredAdjoints.bindSequenceMapRow(typed.row(), members, shared, invariantCount, start != null);
        } else {
            if (start != null) throw new IllegalArgumentException("Only a typed SequenceMap row can thread an RNG cursor");
            var scheduled = ((ScheduledRow) region).row();
            var descriptors = new ArrayList<TensorDescriptor>(members.size() + invariantCount);
            descriptors.addAll(members);
            for (int i = fieldsEnd; i < capturesStart; i++) descriptors.add(operands.get(i).descriptor());
            var body = decoder.decode(scheduled, descriptors, Code.capture(scheduled.captures(), operands, capturesStart));
            var formals = new ArrayList<>(body.formals());
            formals.addAll(body.capturedFormals());
            shared = new ArrayList<>(invariantCount + body.captures().size());
            shared.addAll(operands.subList(fieldsEnd, capturesStart));
            shared.addAll(body.captures());
            row = FunctionBody.recomputing(formals, body.outputs());
        }
        List<SplitSequenceAdjoints.Packed> columns;
        if (start == null) {
            columns = PackedSequenceOps.map(sequences, shared, row);
        } else {
            var mapped = PackedSequenceOps.mapWithRandom(sequences, shared, row, start);
            random.accept(mapped);
            columns = mapped.columns();
        }
        var results = new ArrayList<Tensor>(4 * columns.size());
        for (var column : columns) {
            results.add(column.data());
            results.add(column.offsets());
            results.add(column.dimensions());
            results.add(column.shapeOffsets());
        }
        return results;
    }

    static final class Code {
        private final OnnxGradientRouting routing;
        private final RepeatKernel.Builder block;
        private final Map<Long, String> scalars = new HashMap<>();

        Code(OnnxGradientRouting routing, RepeatKernel.Builder block) {
            this.routing = routing;
            this.block = block;
        }

        Code child(RepeatKernel.Builder child) { return new Code(routing, child); }

        String fresh() { return routing.fresh(); }

        void alias(String input, String output) {
            splice(List.of(input), List.of(output), operands -> operands);
        }

        String constant(ScalarValue value) {
            var output = fresh();
            spliceRegion(List.of(), List.of(output), true, (operands, decoder) -> List.of(decoder.scalar(value)));
            return output;
        }

        void values(List<String> inputs, List<String> outputs, boolean discrete, OnnxGradientRouting.NativeValuePlan plan) {
            if (block != null) throw new IllegalStateException("Collection bridge must be outside a dense replay region");
            routing.spliceValues(inputs, outputs, discrete, plan);
        }

        String scalar(long value) {
            return scalars.computeIfAbsent(value, number -> constant(ScalarValue.int64(number)));
        }

        Packed empty(ValueType.Tensor element) {
            return packed(element, List.of(), in -> PackedSequenceOps.empty(element.descriptor()));
        }

        Packed construct(ValueType.Tensor element, List<String> members) {
            return packed(element, members, in -> PackedSequenceOps.construct(element.descriptor(), in));
        }

        Packed insert(Packed sequence, String value, String position) {
            var inputs = new ArrayList<>(sequence.names());
            inputs.add(value);
            if (position != null) inputs.add(position);
            return packed(sequence.element(), inputs, in -> PackedSequenceOps.insert(fields(in), in.get(4), optional(in, 5)));
        }

        Packed erase(Packed sequence, String position) {
            return packed(sequence.element(), withPosition(sequence, position),
                    in -> PackedSequenceOps.erase(fields(in), optional(in, 4)));
        }

        Packed requirePresent(Packed sequence, String present) {
            return packed(sequence.element(), withPosition(sequence, present),
                    in -> PackedSequenceOps.requirePresent(fields(in), in.get(4)));
        }

        String at(Packed sequence, String position, ValueType.Tensor expected) {
            var output = fresh();
            at(sequence, position, expected, output);
            return output;
        }

        void at(Packed sequence, String position, ValueType.Tensor expected, String output) {
            int rank = expected == null || !expected.descriptor().shape().isRanked() ? -1 : expected.descriptor().shape().rank();
            splice(withPosition(sequence, position), List.of(output),
                    in -> List.of(PackedSequenceOps.at(fields(in), in.get(4), rank)));
        }

        String length(Packed sequence) {
            return dense(List.of(sequence.offsets()), in -> List.of(PackedSequenceOps.length(in.getFirst())));
        }

        void choose(String predicate, RepeatKernel yes, RepeatKernel no, List<String> outputs) {
            var lexical = new LinkedHashSet<>(yes.captures());
            lexical.addAll(no.captures());
            var captures = List.copyOf(lexical);
            var names = new ArrayList<>(List.of(predicate));
            names.addAll(captures);
            spliceRegion(names, outputs, (operands, regions) ->
                    regions.choose(operands.getFirst(), yes, no, capture(captures, operands, 1)));
        }

        void repeat(Scan scan, RepeatKernel region, List<String> inputs, List<String> outputs) {
            var captures = region.captures();
            var layout = scan == null ? null : new OnnxControl.ScanLayout(
                    scan.inputAxes(), scan.reverseInputs(), scan.outputAxes(), scan.reverseOutputs());
            var names = new ArrayList<>(inputs);
            names.addAll(captures);
            spliceRegion(names, outputs, (operands, regions) ->
                    regions.repeat(layout, region, operands.subList(0, inputs.size()),
                            capture(captures, operands, inputs.size())));
        }

        private static Map<String, Tensor> capture(List<String> names, List<Tensor> operands, int start) {
            var values = new HashMap<String, Tensor>();
            for (int i = 0; i < names.size(); i++) values.put(names.get(i), operands.get(start + i));
            return values;
        }

        void map(MapBody region, List<String> captures, List<Packed> columns, List<TensorDescriptor> members,
                 List<String> unchanged, List<Packed> outputs, OnnxGradientRouting.MapReplay replay) {
            var names = new ArrayList<String>();
            columns.forEach(column -> names.addAll(column.names()));
            names.addAll(unchanged);
            names.addAll(captures);
            int dataCount = names.size();
            if (replay != null && replay.randomStart() != null) names.add(replay.randomStart());
            var recorded = replay == null ? List.<String>of() : replay.recorded();
            names.addAll(recorded);
            spliceRegion(names, outputs.stream().flatMap(output -> output.names().stream()).toList(),
                    (operands, decoder) -> {
                        GraphRngState start = null;
                        if (replay != null) {
                            if (replay.ordered()) start = decoder.replayRandom();
                            else if (replay.randomStart() != null) start = GraphRngState.fromTensor(operands.get(dataCount));
                        }
                        return lowerMap(region, members, unchanged.size(), operands.subList(0, dataCount),
                                decoder, start, mapped -> {
                                    if (replay.ordered()) decoder.advanceReplay(mapped.nextState());
                                    if (!recorded.isEmpty())
                                        decoder.recordPrimal(mapped.bindRecordedPrimals(operands.subList(dataCount + 1, operands.size())));
                                });
                    });
        }

        Packed split(ValueType.Tensor element, String data, String sizes, SplitSpec spec) {
            return packed(element, sizes == null ? List.of(data) : List.of(data, sizes),
                    in -> SplitSequenceAdjoints.pack(in.getFirst(), optional(in, 1), spec.axis(), spec.keepDimensions()));
        }

        String concat(Packed sequence, int axis, boolean newAxis) {
            var output = fresh();
            concat(sequence, axis, newAxis, output);
            return output;
        }

        void concat(Packed sequence, int axis, boolean newAxis, String output) {
            splice(sequence.names(), List.of(output), in -> List.of(PackedSequenceOps.concat(fields(in), axis, newAxis)));
        }

        void projectLanes(String lanes, String addresses, String output) {
            splice(List.of(lanes, addresses), List.of(output),
                    in -> List.of(SequenceAdjoints.projectAddresses(in.getFirst(), in.getLast())));
        }

        private Packed packed(ValueType.Tensor element, List<String> inputs,
                              Function<List<Tensor>, SplitSequenceAdjoints.Packed> plan) {
            var result = new Packed(element, fresh(), fresh(), fresh(), fresh());
            splice(inputs, result.names(), in -> {
                var fields = plan.apply(in);
                return List.of(fields.data(), fields.offsets(), fields.dimensions(), fields.shapeOffsets());
            });
            return result;
        }

        private String dense(List<String> inputs, Function<List<Tensor>, List<Tensor>> plan) {
            var output = fresh();
            splice(inputs, List.of(output), plan);
            return output;
        }

        void splice(List<String> inputs, List<String> outputs, Function<List<Tensor>, List<Tensor>> plan) {
            spliceRegion(inputs, outputs, (operands, decoder) -> plan.apply(operands));
        }

        private void spliceRegion(List<String> inputs, List<String> outputs, OnnxGradientRouting.NativePlan plan) {
            spliceRegion(inputs, outputs, false, plan);
        }

        private void spliceRegion(List<String> inputs, List<String> outputs, boolean discrete, OnnxGradientRouting.NativePlan plan) {
            if (block == null) routing.spliceRegion(inputs, outputs, discrete, plan);
            else {
                routing.chargeNested();
                block.schedule.add(new NativeInvocation(List.copyOf(inputs), List.copyOf(outputs), plan));
            }
        }

        private static List<String> withPosition(Packed sequence, String position) {
            if (position == null) return sequence.names();
            return List.of(sequence.data(), sequence.offsets(), sequence.dimensions(), sequence.shapeOffsets(), position);
        }

        private static SplitSequenceAdjoints.Packed fields(List<Tensor> in) {
            return fields(in, 0);
        }

        private static SplitSequenceAdjoints.Packed fields(List<Tensor> in, int at) {
            return new SplitSequenceAdjoints.Packed(in.get(at), in.get(at + 1), in.get(at + 2), in.get(at + 3));
        }

        private static Optional<Tensor> optional(List<Tensor> in, int index) {
            return index < in.size() ? Optional.of(in.get(index)) : Optional.empty();
        }

    }
}
