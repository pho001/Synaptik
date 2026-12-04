package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.ops.IfOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiPredicate;
import java.util.function.Function;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxControl {
    record Rng(Tensor input, Tensor next) {}

    record Body(List<Tensor> formals, List<Tensor> outputs, List<Tensor> captures, List<Tensor> capturedFormals,
                Rng rng, boolean runtimeDependent, Set<Dimension> runtimeExtents) {
        Body carryRng(int input, int output) {
            return new Body(insert(formals, input, rng.input()), insert(outputs, output, rng.next()),
                    captures, capturedFormals, null, runtimeDependent, runtimeExtents);
        }

        private Body captureRng(Tensor state) {
            var slot = rng;
            if (slot == null) {
                var unchanged = Tensor.input(state.descriptor());
                slot = new Rng(unchanged, unchanged);
            }
            return new Body(formals, insert(outputs, outputs.size(), slot.next()),
                    insert(captures, captures.size(), state), insert(capturedFormals, capturedFormals.size(), slot.input()),
                    null, runtimeDependent, runtimeExtents);
        }
    }

    record Result(List<Tensor> outputs, Tensor rng, List<Tensor> primal) {}

    static Result separateRng(List<Tensor> outputs, int slot) {
        return separateRng(outputs, slot, false);
    }

    static Result separateRng(List<Tensor> outputs, int slot, boolean observe) {
        if (slot < 0) return new Result(outputs, null, List.of());
        var visible = new ArrayList<>(outputs);
        var next = visible.remove(slot);
        return new Result(visible, next, observe ? RuntimeControlOps.primalResults(next) : List.of());
    }

    static List<Tensor> insert(List<Tensor> values, int at, Tensor value) {
        var result = new ArrayList<>(values);
        result.add(at, value);
        return result;
    }

    private OnnxControl() {}

    static Boolean knownPredicate(Tensor condition, Map<Tensor, ScalarValue> literals) {
        var scalar = scalarValue(condition, literals, Map.of());
        return scalar != null && scalar.dataType() == DataType.BOOL ? scalar.booleanValue() : null;
    }

    static Result inline(Body branch, Supplier<Tensor> rng) {
        int slot = -1;
        if (branch.rng() != null) {
            slot = branch.outputs().size();
            branch = branch.captureRng(rng.get());
        }
        var bindings = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < branch.captures().size(); i++)
            bindings.put(branch.capturedFormals().get(i), branch.captures().get(i));
        return separateRng(TensorExpressions.substitute(branch.outputs(), bindings), slot);
    }

    static Result conditional(Tensor condition, Body whenTrue, Body whenFalse, Supplier<Tensor> rng, boolean forceRuntime) {
        require(condition.descriptor().dataType() == DataType.BOOL, "If condition must be a single BOOL element");
        if (condition.descriptor().shape().rank() != 0) condition = condition.reshape(Shape.scalar());
        int slot = -1;
        if (whenTrue.rng() != null || whenFalse.rng() != null) {
            slot = whenTrue.outputs().size();
            var state = rng.get();
            whenTrue = whenTrue.captureRng(state);
            whenFalse = whenFalse.captureRng(state);
        }
        var captures = new LinkedHashSet<>(whenTrue.captures());
        captures.addAll(whenFalse.captures());
        var operands = List.copyOf(captures);
        var yes = conditionalBody(whenTrue, operands);
        var no = conditionalBody(whenFalse, operands);
        var outputs = (forceRuntime && slot >= 0) || whenTrue.runtimeDependent() || whenFalse.runtimeDependent()
                || !yes.outputDescriptors().equals(no.outputDescriptors())
                ? RuntimeControlOps.conditional(condition, operands, yes, no)
                : IfOps.apply(condition, operands, yes, no);
        return separateRng(outputs, slot, forceRuntime);
    }

    private static FunctionBody conditionalBody(Body branch, List<Tensor> operands) {
        var captures = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < branch.captures().size(); i++)
            captures.put(branch.captures().get(i), branch.capturedFormals().get(i));
        var formals = operands.stream().map(operand ->
                captures.computeIfAbsent(operand, value -> Tensor.input(value.descriptor()))).toList();
        return FunctionBody.recomputing(formals, branch.outputs());
    }

    record ScanLayout(List<Integer> inputAxes, List<Boolean> reverseInputs, List<Integer> outputAxes, List<Boolean> reverseOutputs) {}

    static ScanLayout scanLayout(Map<String, AttributeProto> attributes, int inputCount, int bodyOutputCount) {
        int streams = Math.toIntExact(integerAttribute(attributes.get("num_scan_inputs"), 0));
        require(streams > 0 && streams <= inputCount, "Invalid Scan num_scan_inputs");
        int emissions = bodyOutputCount - (inputCount - streams);
        require(emissions >= 0, "Scan body has too few outputs");
        return new ScanLayout(OnnxNativeScan.axes(attributes, "scan_input_axes", streams),
                OnnxNativeScan.directions(attributes, "scan_input_directions", streams),
                OnnxNativeScan.axes(attributes, "scan_output_axes", emissions),
                OnnxNativeScan.directions(attributes, "scan_output_directions", emissions));
    }

    static Result scan(List<Tensor> inputs, ScanLayout layout,
                       Function<List<TensorDescriptor>, Body> parse, BiPredicate<Dimension, Dimension> sameTime,
                       Supplier<Tensor> rng, boolean observe) {
        require(inputs.stream().allMatch(java.util.Objects::nonNull), "Scan requires named state and sequence inputs");
        int sequences = layout.inputAxes().size();
        int carries = inputs.size() - sequences;
        int emissions = layout.outputAxes().size();

        var normalized = new ArrayList<Tensor>(sequences);
        var descriptors = new ArrayList<TensorDescriptor>(inputs.size());
        inputs.subList(0, carries).forEach(value -> descriptors.add(value.descriptor()));
        Dimension time = null;
        boolean runtimeLayout = false;
        for (int i = 0; i < sequences; i++) {
            var input = inputs.get(carries + i);
            var sequence = Scan.toTimeMajor(input, layout.inputAxes().get(i), layout.reverseInputs().get(i));
            var shape = sequence.descriptor().shape();
            if (shape.isRanked()) {
                var extent = shape.dimension(0);
                if (time == null) time = extent;
                else if (!sameTime.test(time, extent)) runtimeLayout = true;
                shape = StructuredInference.sliceShape(shape);
            } else runtimeLayout = true;
            normalized.add(sequence);
            descriptors.add(input.descriptor().withShape(shape));
        }
        var body = parse.apply(descriptors);
        var initial = inputs.subList(0, carries);
        int rngSlot = -1;
        if (body.rng() != null) {
            rngSlot = carries;
            initial = insert(initial, carries, rng.get());
            body = body.carryRng(carries, carries);
        }
        int state = initial.size();
        List<Tensor> outputs;
        List<Tensor> history;
        if (runtimeLayout || (observe && rngSlot >= 0) || body.runtimeDependent()) {
            var formals = new ArrayList<>(body.formals());
            formals.addAll(body.capturedFormals());
            var results = Scan.applyRuntimeFixed(initial, normalized, body.captures(), FunctionBody.recomputing(formals, body.outputs()));
            outputs = new ArrayList<>(results.subList(0, state));
            history = results.subList(state, results.size());
        } else {
            var scan = new ScanBody(body.formals().subList(0, state), body.formals().subList(state, body.formals().size()),
                    body.capturedFormals(), body.outputs().subList(0, state), body.outputs().subList(state, body.outputs().size()));
            var result = Scan.apply(initial, normalized, body.captures(), scan, false);
            outputs = new ArrayList<>(result.finalCarry());
            history = result.outputs();
        }
        for (int i = 0; i < emissions; i++) {
            outputs.add(Scan.fromTimeMajor(history.get(i), layout.outputAxes().get(i), layout.reverseOutputs().get(i)));
        }
        return separateRng(outputs, rngSlot, observe);
    }

    private static long[] scanAttribute(Map<String, AttributeProto> attrs, String name, int count) {
        var attribute = attrs.get(name);
        var values = attribute == null ? new long[count] : OnnxShapeOps.integers(attribute, name);
        require(values.length == count, "Wrong " + name + " length");
        return values;
    }

    static long[] scanDirections(Map<String, AttributeProto> attrs, String name, int count) {
        var directions = scanAttribute(attrs, name, count);
        for (long direction : directions) require(direction == 0 || direction == 1, "Invalid " + name + " flag");
        return directions;
    }

    static Result loop(List<Tensor> inputs, long opset, Map<Tensor, ScalarValue> constants,
                       Function<List<TensorDescriptor>, Body> parse, Function<Tensor, Tensor> runtimeSequence,
                       Supplier<Tensor> rng, boolean observe) {
        require(inputs.size() >= (opset < 11 ? 3 : 2)
                        && inputs.subList(2, inputs.size()).stream().allMatch(java.util.Objects::nonNull),
                "Loop requires positional optional inputs and named carry inputs (at least one carry before opset 11)");
        Tensor max = inputs.get(0);
        boolean useCondition = inputs.get(1) != null;
        require(max != null || useCondition, "Loop requires a trip count or an initial condition to terminate");
        // An omitted condition starts the body with true but does not control termination.
        Tensor condition = useCondition ? inputs.get(1) : scalar(ScalarValue.bool(true));
        var index = scalar(ScalarValue.int64(0));
        require(max == null || max.descriptor().equals(index.descriptor()), "Loop limit must be scalar INT64");
        require(condition.descriptor().equals(new TensorDescriptor(DataType.BOOL, Shape.scalar())),
                "Loop condition must be scalar BOOL");
        var carry = inputs.subList(2, inputs.size());
        var descriptors = new ArrayList<>(List.of(index.descriptor(), condition.descriptor()));
        carry.forEach(value -> descriptors.add(value.descriptor()));
        var body = parse.apply(descriptors);
        boolean changing = !body.formals().stream().map(Tensor::descriptor).toList().equals(descriptors);
        int rngSlot = -1;
        if (body.rng() != null) {
            rngSlot = carry.size();
            carry = insert(carry, rngSlot, rng.get());
            body = body.carryRng(rngSlot + 2, rngSlot + 1);
        }
        require(body.outputs().size() >= carry.size() + 1
                        && body.outputs().getFirst().descriptor().equals(condition.descriptor()), "Invalid Loop body results");
        for (int i = 0; i < carry.size(); i++) {
            changing |= !carry.get(i).descriptor().equals(body.outputs().get(i + 1).descriptor());
        }
        if ((observe && rngSlot >= 0) || changing || body.runtimeDependent()) {
            return runtimeLoop(index, condition, max, useCondition, carry, body, rngSlot, observe);
        }
        // Keep the iteration boundary of a composite region, even for carry-only loops.
        // A fixed carry descriptor does not make nested branches or loops a single compiled step.
        var region = loopRegion(body);
        if (region.producers().stream().anyMatch(producer -> producer.operation() instanceof StructuredOperation.If
                || producer.operation() instanceof StructuredOperation.While))
            return runtimeLoop(index, condition, max, useCondition, carry, body, region, rngSlot, observe);

        if (body.outputs().size() == carry.size() + 1) {
            var result = whileLoop(index, condition, max, useCondition, carry, body, false);
            return separateRng(result.subList(2, result.size()), rngSlot);
        }
        Long count = steps(max, condition, useCondition, carry, body, constants);
        var initial = new ArrayList<Tensor>(List.of(condition));
        initial.addAll(carry);
        int state = initial.size();
        var emissions = body.outputs().subList(state, body.outputs().size());
        Tensor sequence;
        ScanBody scan;
        int firstCarry = 1;
        if (count != null) {
            sequence = Tensor.iota(Shape.of(count), 0, DataType.INT64);
            scan = new ScanBody(body.formals().subList(1, body.formals().size()), List.of(body.formals().getFirst()),
                    body.capturedFormals(), body.outputs().subList(0, state), emissions);
        } else {
            boolean countOnly = !useCondition || (max != null && forwarded(body.outputs().getFirst()) == body.formals().get(1));
            if (rngSlot >= 0 && !countOnly) return runtimeLoop(index, condition, max, useCondition, carry, body, region, rngSlot, false);
            var actual = countOnly
                    ? (useCondition ? Tensor.where(condition, max.maximum(index), index) : max.maximum(index))
                    : whileLoop(index, condition, max, true, carry, body, true).getFirst();
            sequence = runtimeSequence.apply(actual);
            var tick = Tensor.input(DataType.BOOL, Shape.scalar());
            var next = new ArrayList<>(List.of(nextIndex(body)));
            next.addAll(body.outputs().subList(0, state));
            scan = new ScanBody(body.formals(), List.of(tick), body.capturedFormals(), next, emissions);
            initial.addFirst(index);
            firstCarry++;
        }
        var result = Scan.apply(initial, List.of(sequence), body.captures(), scan, false);
        var outputs = new ArrayList<>(result.finalCarry().subList(firstCarry, initial.size()));
        outputs.addAll(result.outputs());
        return separateRng(outputs, rngSlot);
    }

    private static Result runtimeLoop(Tensor zero, Tensor condition, Tensor max, boolean useCondition,
                                      List<Tensor> carry, Body body, int rngSlot, boolean observe) {
        return runtimeLoop(zero, condition, max, useCondition, carry, body, loopRegion(body), rngSlot, observe);
    }

    private static FunctionBody loopRegion(Body body) {
        var formals = new ArrayList<>(body.formals());
        formals.addAll(body.capturedFormals());
        return FunctionBody.recomputing(formals, body.outputs());
    }

    private static Result runtimeLoop(Tensor zero, Tensor condition, Tensor max, boolean useCondition,
                                      List<Tensor> carry, Body body, FunctionBody region, int rngSlot, boolean observe) {
        var outputs = RuntimeControlOps.loop(
                max == null ? zero : max, condition, carry, body.captures(), region, max != null, useCondition);
        return separateRng(outputs, rngSlot, observe);
    }

    private static List<Tensor> whileLoop(Tensor index, Tensor condition, Tensor max, boolean useCondition,
                                          List<Tensor> carry, Body body, boolean copyBody) {
        var invariants = new ArrayList<>(body.captures());
        var formals = new ArrayList<>(body.formals());
        formals.addAll(body.capturedFormals());
        if (max != null) {
            invariants.add(max);
            formals.add(Tensor.input(max.descriptor()));
        }
        var conditionFormals = formals.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var test = max == null ? conditionFormals.get(1) : conditionFormals.getFirst().lessThan(conditionFormals.getLast());
        if (max != null && useCondition) test = test.logicalAnd(conditionFormals.get(1));
        var initial = new ArrayList<>(List.of(index, condition));
        initial.addAll(carry);
        var next = new ArrayList<>(List.of(nextIndex(body)));
        next.addAll(body.outputs().subList(0, 1 + carry.size()));
        var step = new FunctionBody(formals, next);
        return While.apply(initial, invariants, new FunctionBody(conditionFormals, List.of(test)), copyBody ? copy(step) : step);
    }

    private static FunctionBody copy(FunctionBody body) {
        var inputs = body.inputDescriptors().stream().map(Tensor::input).toList();
        return new FunctionBody(inputs, TensorExpressions.inline(body, inputs));
    }

    private static Tensor nextIndex(Body body) { return body.formals().getFirst().add(ScalarValue.int64(1)); }

    private static Tensor forwarded(Tensor value) {
        while (value.provenance().isPresent()) {
            var producer = value.provenance().orElseThrow().producer();
            if (!(producer.operation() instanceof IndexOperation.Contiguous)) break;
            value = producer.inputs().getFirst();
        }
        return value;
    }

    private static Long steps(Tensor max, Tensor condition, boolean useCondition, List<Tensor> carry, Body body,
                              Map<Tensor, ScalarValue> constants) {
        var limit = max == null ? null : scalarValue(max, constants, Map.of());
        long maximum = limit == null ? Long.MAX_VALUE : Math.max(0, limit.int64Value());
        if (!useCondition) return limit == null ? null : maximum;
        if (maximum == 0) return 0L;
        var active = scalarValue(condition, constants, Map.of());
        if (active != null && !active.booleanValue()) return 0L;
        if ((max != null && limit == null) || active == null) return null;
        if (limit != null && forwarded(body.outputs().getFirst()) == body.formals().get(1)) return maximum;
        var state = carry.stream().map(value -> scalarValue(value, constants, Map.of())).toList();
        var captured = new IdentityHashMap<Tensor, ScalarValue>();
        for (int i = 0; i < body.captures().size(); i++)
            captured.put(body.capturedFormals().get(i), scalarValue(body.captures().get(i), constants, Map.of()));
        long i = 0;
        while (i < maximum) {
            if (active == null) return null;
            if (!active.booleanValue()) break;
            if (i == Onnx.MAX_NODES) return null;
            var known = new IdentityHashMap<>(captured);
            known.put(body.formals().getFirst(), ScalarValue.int64(i++));
            known.put(body.formals().get(1), active);
            for (int s = 0; s < state.size(); s++) known.put(body.formals().get(s + 2), state.get(s));
            active = scalarValue(body.outputs().getFirst(), constants, known);
            var next = new ArrayList<ScalarValue>();
            for (int s = 0; s < state.size(); s++) next.add(scalarValue(body.outputs().get(s + 1), constants, known));
            state = next;
        }
        return i;
    }

    private static ScalarValue scalarValue(Tensor root, Map<Tensor, ScalarValue> constants, Map<Tensor, ScalarValue> seed) {
        var known = new IdentityHashMap<>(seed);
        var pending = new ArrayDeque<Tensor>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var value = pending.getLast();
            if (known.containsKey(value)) { pending.removeLast(); continue; }
            if (constants.containsKey(value)) { known.put(value, constants.get(value)); continue; }
            var shape = value.descriptor().shape();
            var producer = shape.isRanked() && shape.rank() == 0 ? value.provenance().map(p -> p.producer()).orElse(null) : null;
            if (producer == null) { known.put(value, null); continue; }
            var unknown = producer.inputs().stream().filter(input -> !known.containsKey(input)).findFirst();
            if (unknown.isPresent()) { pending.add(unknown.get()); continue; }
            var args = producer.inputs().stream().map(known::get).toList();
            if (args.contains(null)) { known.put(value, null); continue; }
            known.put(value, switch (producer.operation()) {
                case Operation.Full full -> full.value();
                case IndexOperation.Contiguous _ -> args.getFirst();
                case Operation.Add _ -> plus(args.get(0), args.get(1));
                case ElementwiseOperation.ScalarAdd add -> plus(args.getFirst(), add.value());
                case ElementwiseOperation.LogicalAnd _ -> ScalarValue.bool(args.get(0).booleanValue() && args.get(1).booleanValue());
                case ElementwiseOperation.LessThan _ -> less(args.get(0), args.get(1));
                case ElementwiseOperation.EqualTo _ -> args.getFirst().dataType().isIntegral()
                        ? ScalarValue.bool(args.getFirst().equals(args.getLast())) : null;
                case Operation.Cast cast -> cast(args.getFirst(), cast.targetDataType());
                default -> null;
            });
        }
        return known.get(root);
    }

    private static ScalarValue less(ScalarValue a, ScalarValue b) {
        if (a.dataType() != b.dataType()) return null;
        return switch (a.dataType()) {
            case INT32 -> ScalarValue.bool(a.int32Value() < b.int32Value());
            case INT64 -> ScalarValue.bool(a.int64Value() < b.int64Value());
            case FLOAT32 -> ScalarValue.bool(a.float32Value() < b.float32Value());
            case FLOAT64 -> ScalarValue.bool(a.float64Value() < b.float64Value());
            default -> null;
        };
    }

    private static ScalarValue plus(ScalarValue a, ScalarValue b) {
        if (a.dataType() != b.dataType()) return null;
        return switch (a.dataType()) {
            case INT32 -> ScalarValue.int32(a.int32Value() + b.int32Value());
            case INT64 -> ScalarValue.int64(a.int64Value() + b.int64Value());
            case FLOAT32 -> ScalarValue.float32(a.float32Value() + b.float32Value());
            case FLOAT64 -> ScalarValue.float64(a.float64Value() + b.float64Value());
            default -> null;
        };
    }

    private static ScalarValue cast(ScalarValue value, DataType type) {
        if (value.dataType() == type) return value;
        if (!value.dataType().isIntegral()) return null;
        long integral = value.dataType() == DataType.INT32 ? value.int32Value() : value.int64Value();
        return switch (type) {
            case INT32 -> ScalarValue.int32((int) integral);
            case INT64 -> ScalarValue.int64(integral);
            case FLOAT32 -> ScalarValue.float32(integral);
            case FLOAT64 -> ScalarValue.float64(integral);
            default -> null;
        };
    }

    private static Tensor scalar(ScalarValue value) { return Tensor.full(Shape.scalar(), value); }
}
