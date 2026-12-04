package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints.DenseRow;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.function.Function;

/** Lexical lookup and dense SSA construction inside a Gradient dependency slice. */
interface OnnxGradientRouting {
    /** Finds a producer that can be matched as ONNX syntax, not a scheduled native definition. */
    NodeProto producer(String name);
    /** Finds a typed tensor definition when a lazy member needs to localize its dependency cone. */
    OnnxImport.NativeInvocation nativeProducer(String name);
    /** A descriptor-independent plan with its native operand list available before binding the point. */
    OnnxImport.NativeInvocation preparedInvocation(NodeProto node);
    /** Finds the native instruction retained by first import, using exact local types for nested bodies. */
    OnnxImport.NativeInvocation retainedInvocation(NodeProto node, Function<String, ValueType> nestedPoint);
    /** Returns the immutable literal of a first-import constant publication, if retained. */
    OnnxImport.NativeLiteral retainedLiteral(NodeProto node);
    /** A lexical member uses the enclosing gradient's replacement bindings and first-import instructions. */
    OnnxImport.NativeInvocation retainedMember(NodeProto node);
    NestedOrigin nestedOrigin(Block block);
    ValueType type(String name);
    ValueType stableType(String name);
    OptionalLong scalarIndex(String name);
    long[] vectorIndex(String name);
    String fresh();
    String bindIndices(long[] indices);
    OnnxImport.NativeInvocation rebindInvocation(OnnxImport.NativeInvocation invocation, Map<String, String> names, List<String> outputs);
    MapRegion sequenceMap(NodeProto node);
    Step typedStep(NodeProto node);
    String predicateInput(If branch);

    default Step typedProducer(String name) {
        var node = producer(name);
        return node == null ? null : typedStep(node);
    }

    List<String> replayState(NodeProto node, DenseRow row);
    MapReplay mapReplay(NodeProto node, OnnxPackedSequenceOps.TypedRow typed);
    void validate(String name);

    /** First-import bindings of a native block, including the origins of its dense leaves. */
    record NestedOrigin(Map<String, NodeProto> producers, Map<String, ValueInfoProto> annotations,
                        Map<String, OnnxImport.NativeLiteral> literals, Set<String> initializers) {
        static final NestedOrigin EMPTY = new NestedOrigin(Map.of(), Map.of(), Map.of(), Set.of());

        ValueType annotation(String name) {
            var info = annotations.get(name);
            return info == null ? null : OnnxValueTypes.read(info.getType());
        }
    }

    /** Some mixed maps have a selected-column projection but no packed recipe for every result. */
    record MapRegion(SequenceMap map, Optional<DenseRow> row, boolean stochastic) {}

    /** The scheduled dense row body may be genuinely pure even if its wire syntax contains Dropout. */
    record MapReplay(String randomStart, boolean ordered, List<String> recorded) {}

    @FunctionalInterface
    interface NativePlan { List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions); }

    interface SignalPlan extends NativePlan {}

    void spliceRegion(List<String> inputs, List<String> outputs, boolean discrete, NativePlan plan);
    void chargeNested();

    @FunctionalInterface
    interface NativeValuePlan { Step lower(List<Port> operands, List<String> outputs); }

    /** Structured collection bridges are fixed inputs of the tensor slice, not wire operators. */
    void spliceValues(List<String> arguments, List<String> outputs, boolean discrete, NativeValuePlan plan);

    default String spliceValue(List<String> inputs, boolean discrete, NativeValuePlan plan) {
        var output = fresh();
        spliceValues(inputs, List.of(output), discrete, plan);
        return output;
    }

    default String editSequence(String sequence, String member, String position) {
        var inputs = new ArrayList<String>(3);
        inputs.add(sequence);
        if (member != null) inputs.add(member);
        if (!position.isEmpty()) inputs.add(position);
        return spliceValue(inputs, true, (operands, outputs) -> {
            var index = position.isEmpty() ? Optional.<Port>empty() : Optional.of(operands.getLast());
            return member == null ? StructuredOps.sequenceErase(outputs.getFirst(), operands.getFirst(), index)
                    : StructuredOps.sequenceInsert(outputs.getFirst(), operands.getFirst(), operands.get(1), index);
        });
    }

    default void selectSequence(String sequence, String index, String output, boolean discrete) {
        spliceValues(List.of(sequence, index), List.of(output), discrete, (operands, names) ->
                StructuredOps.sequenceAt(names.getFirst(), operands.getFirst(), operands.getLast()));
    }

    default String splitSequence(String sequence, String sizes, int axis, boolean keepDims) {
        var inputs = sizes.isEmpty() ? List.of(sequence) : List.of(sequence, sizes);
        return spliceValue(inputs, true, (operands, names) -> StructuredOps.split(names.getFirst(), operands.getFirst(),
                operands.size() == 1 ? Optional.empty() : Optional.of(operands.getLast()), axis, keepDims));
    }

    default String sequenceAddresses(String sequence, String offset) {
        var result = fresh();
        spliceValues(List.of(sequence, offset), List.of(result), true, (inputs, outputs) ->
                CollectionAdjoints.sequenceAddresses(inputs.getFirst().name(),
                        (ValueType.Sequence) inputs.getFirst().type(), inputs.getLast(), outputs.getFirst()));
        return result;
    }

    /** Schedules a native tensor expression in the enclosing replay slice. */
    default void splice(List<String> inputs, List<String> outputs, Function<List<Tensor>, List<Tensor>> plan) {
        spliceRegion(inputs, outputs, (operands, decoder) -> plan.apply(operands));
    }

    default String spliceDiscrete(List<String> inputs, Function<List<Tensor>, Tensor> plan) {
        var output = fresh();
        spliceRegion(inputs, List.of(output), true, (operands, decoder) -> List.of(plan.apply(operands)));
        return output;
    }

    default void spliceRegion(List<String> inputs, List<String> outputs, NativePlan plan) {
        spliceRegion(inputs, outputs, false, plan);
    }
}
