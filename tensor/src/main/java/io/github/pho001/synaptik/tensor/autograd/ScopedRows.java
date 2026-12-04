package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.*;
import static io.github.pho001.synaptik.tensor.autograd.WhileVjpRules.*;

/**
 * Materializes lexical row control as ordinary operations. Pointwise operands are
 * broadcast before masking, so AD masks local cotangents before reducing shared inputs.
 * Coordinate movement retains vector geometry. Other nonlinear primitives visit
 * eligible singleton rows lazily, adding O(B) work without a row tape.
 */
final class ScopedRows {
    private ScopedRows() {}

    static List<Tensor> staged(Operation op, List<Tensor> inputs, Tensor eligible, List<TensorDescriptor> outputs) {
        if (!(op instanceof StructuredOperation.If || op instanceof StructuredOperation.While)) {
            if (eligible == null) return new TensorProducer(op, inputs).outputs();
            return guard(eligible, inputs, f -> new TensorProducer(op, f).outputs(), outputs);
        }
        if (eligible == null) return operation(op, inputs, List.of(), outputs, List.of(), null, true);
        var yes = formals(inputs);
        var no = formals(inputs);
        return RuntimeControlOps.conditional(eligible, inputs,
                FunctionBody.recomputing(yes, operation(op, yes, List.of(), outputs, List.of(), null, true)),
                FunctionBody.recomputing(no, outputs.stream().map(WhileVjpRules::zero).toList()));
    }

    static List<Tensor> operation(Operation operation, List<Tensor> inputs,
            List<Scan.ValueSemantics> inputFacts, List<TensorDescriptor> outputs,
            List<Scan.ValueSemantics> outputFacts, Tensor active, boolean staged) {
        if (operation instanceof StructuredOperation.If conditional)
            return conditional(conditional, inputs, inputFacts, active, staged);
        if (operation instanceof StructuredOperation.While loop)
            return loop(loop, inputs, inputFacts, active, staged);
        if (active == null) return new TensorProducer(operation, inputs).outputs();
        boolean row = inputFacts.stream().anyMatch(f -> f.rowAxis().isPresent());
        if (!row) return guard(active.any(), inputs, formals -> new TensorProducer(operation, formals).outputs(), outputs);
        if (pointwise(operation)) {
            OptionalInt axis = outputFacts.getFirst().rowAxis();
            Shape shape = outputs.getFirst().shape();
            List<Tensor> operands = inputs.stream().map(value -> mask(value.expand(shape), active, axis)).toList();
            Tensor result = guard(active.any(), operands, f -> new TensorProducer(operation, f).outputs(), outputs).getFirst();
            return List.of(mask(result, active, axis));
        }
        // Linear coordinate movement and bilinear contractions can retain their geometry:
        // mask both row operands before the operation, and row results afterwards.
        if (vectorSafe(operation)) {
            var operands = new ArrayList<Tensor>();
            for (int i = 0; i < inputs.size(); i++) operands.add(mask(inputs.get(i), active, inputFacts.get(i).rowAxis()));
            List<Tensor> result = guard(active.any(), operands, f -> new TensorProducer(operation, f).outputs(), outputs);
            var masked = new ArrayList<Tensor>();
            for (int i = 0; i < result.size(); i++) masked.add(mask(result.get(i), active, outputFacts.get(i).rowAxis()));
            return masked;
        }
        int count = outputs.size();
        var initial = new ArrayList<Tensor>(); initial.add(integer(0));
        for (TensorDescriptor descriptor : outputs) initial.add(zero(descriptor));
        Tensor rows = Tensor.full(active.descriptor().shape(), io.github.pho001.synaptik.tensor.dtype.ScalarValue.int64(1)).sum();
        var invariants = new ArrayList<>(inputs); invariants.add(active); invariants.add(rows);
        var all = new ArrayList<>(initial); all.addAll(invariants);
        List<Tensor> cf = formals(all), bf = formals(all);
        Tensor index = bf.getFirst(), enabled = bf.get(bf.size() - 2).gather(index, 0);
        List<Tensor> source = bf.subList(count + 1, count + 1 + inputs.size());
        var singletons = new ArrayList<Tensor>();
        for (int i = 0; i < source.size(); i++) {
            OptionalInt axis = inputFacts.get(i).rowAxis();
            singletons.add(axis.isPresent() ? source.get(i).gather(index.reshape(1), axis.getAsInt()) : source.get(i));
        }
        List<TensorDescriptor> singletonOutputs = OperationInference.infer(operation, singletons.stream().map(Tensor::descriptor).toList());
        List<Tensor> step = guard(enabled, singletons,
                f -> new TensorProducer(operation, f).outputs(), singletonOutputs);
        var next = new ArrayList<Tensor>(); next.add(index.add(integer(1)));
        for (int i = 0; i < count; i++) {
            Tensor previous = bf.get(1 + i), value = step.get(i);
            OptionalInt axis = outputFacts.get(i).rowAxis();
            if (axis.isPresent()) next.add(update(previous, value, index, axis.getAsInt()));
            else if (outputFacts.get(i).terminal()) next.add(previous.add(value));
            else next.add(choose(enabled, value, previous));
        }
        return While.apply(initial, invariants,
                new FunctionBody(cf, List.of(cf.getFirst().lessThan(cf.getLast()))),
                new FunctionBody(bf, next)).subList(1, count + 1);
    }

    private static List<Tensor> conditional(StructuredOperation.If operation, List<Tensor> inputs,
            List<Scan.ValueSemantics> facts, Tensor active, boolean staged) {
        var actuals = new ArrayList<>(inputs.subList(1, inputs.size()));
        int count = actuals.size();
        if (active != null) actuals.add(active);
        List<Tensor> yes = formals(actuals), no = formals(actuals);
        var captures = active == null ? facts : facts.subList(1, facts.size());
        var left = function(operation.whenTrue(), yes.subList(0, count), captures, active == null ? null : yes.getLast(), staged);
        var right = function(operation.whenFalse(), no.subList(0, count), captures, active == null ? null : no.getLast(), staged);
        var a = new ArrayList<Tensor>(); var b = new ArrayList<Tensor>();
        for (int i = 0; i < operation.whenTrue().outputs().size(); i++) {
            a.add(left.get(operation.whenTrue().outputs().get(i))); b.add(right.get(operation.whenFalse().outputs().get(i)));
        }
        for (Tensor value : operation.whenTrue().retainedValues()) { a.add(left.get(value)); b.add(zero(left.get(value))); }
        for (Tensor value : operation.whenFalse().retainedValues()) { a.add(zero(right.get(value))); b.add(right.get(value)); }
        var whenTrue = FunctionBody.recomputing(yes, a);
        var whenFalse = FunctionBody.recomputing(no, b);
        return staged ? RuntimeControlOps.conditional(inputs.getFirst(), actuals, whenTrue, whenFalse)
                : ClosedVjp.conditional(inputs.getFirst(), actuals, whenTrue, whenFalse);
    }

    private static List<Tensor> loop(StructuredOperation.While operation, List<Tensor> inputs,
            List<Scan.ValueSemantics> facts, Tensor active, boolean staged) {
        var actuals = new ArrayList<>(inputs);
        if (active != null) actuals.add(active);
        List<Tensor> cf = formals(actuals), bf = formals(actuals);
        Tensor eligible = active == null ? null : cf.getLast();
        var condition = function(operation.condition(), cf.subList(0, inputs.size()), facts, eligible, staged);
        var body = function(operation.body(), bf.subList(0, inputs.size()), facts, active == null ? null : bf.getLast(), staged);
        int carries = operation.carryCount();
        var invariants = actuals.subList(carries, actuals.size());
        var predicateValue = condition.get(operation.condition().outputs().getFirst());
        if (eligible != null) predicateValue = predicateValue.logicalAnd(eligible.any());
        var conditionBody = FunctionBody.recomputing(cf, List.of(predicateValue));
        var next = operation.body().outputs().stream().map(body::get).toList();
        if (!staged)
            return While.apply(inputs.subList(0, carries), invariants, conditionBody, new FunctionBody(bf, next));

        var predicate = TensorExpressions.inline(conditionBody, actuals).getFirst();
        var nextArguments = new ArrayList<>(next);
        nextArguments.addAll(bf.subList(carries, bf.size()));
        var results = new ArrayList<>(TensorExpressions.inline(conditionBody, nextArguments));
        results.addAll(next);
        var formals = new ArrayList<>(List.of(Tensor.input(integer(0).descriptor()), Tensor.input(bool(true).descriptor())));
        formals.addAll(bf);
        return RuntimeControlOps.loop(integer(0), predicate, inputs.subList(0, carries), invariants,
                FunctionBody.recomputing(formals, results), false, true);
    }

    static IdentityHashMap<Tensor, Tensor> function(FunctionBody body, List<Tensor> inputs,
            List<Scan.ValueSemantics> inputFacts, Tensor active, boolean staged) {
        if (active == null) {
            var values = new IdentityHashMap<Tensor, Tensor>();
            for (int i = 0; i < inputs.size(); i++) values.put(body.formals().get(i), inputs.get(i));
            for (var producer : body.producers()) {
                var result = staged(producer.operation(), producer.inputs().stream().map(values::get).toList(),
                        null, producer.outputDescriptors());
                for (int i = 0; i < result.size(); i++) values.put(producer.output(i), result.get(i));
            }
            return values;
        }
        var values = new IdentityHashMap<Tensor, Tensor>();
        var facts = new IdentityHashMap<Tensor, Scan.ValueSemantics>();
        Dimension batch = active.descriptor().shape().dimension(0);
        for (int i = 0; i < inputs.size(); i++) {
            values.put(body.formals().get(i), mask(inputs.get(i), active, inputFacts.get(i).rowAxis()));
            facts.put(body.formals().get(i), inputFacts.get(i));
        }
        for (TensorProducer producer : body.producers()) {
            List<Scan.ValueSemantics> operandFacts = producer.inputs().stream().map(facts::get).toList();
            var resultFacts = ScanSemantics.ordinary(producer.operation(), producer.inputs().stream().map(Tensor::descriptor).toList(),
                    operandFacts, producer.outputDescriptors(), batch);
            List<Tensor> result = operation(producer.operation(), producer.inputs().stream().map(values::get).toList(),
                    operandFacts, producer.outputDescriptors(), resultFacts, active, staged);
            for (int i = 0; i < result.size(); i++) { values.put(producer.output(i), result.get(i)); facts.put(producer.output(i), resultFacts.get(i)); }
        }
        return values;
    }

    static Tensor mask(Tensor value, Tensor active, OptionalInt row) {
        return row.isEmpty() ? value : choose(predicate(value, active, row), value, zero(value));
    }
    static Tensor predicate(Tensor value, Tensor active, OptionalInt row) {
        if (row.isEmpty()) return active.any();
        Dimension[] dimensions = new Dimension[value.descriptor().shape().rank()]; Arrays.fill(dimensions, new StaticDimension(1));
        dimensions[row.getAsInt()] = active.descriptor().shape().dimension(0);
        return active.reshape(Shape.ofDimensions(dimensions)).expand(value.descriptor().shape());
    }
    static Tensor update(Tensor base, Tensor value, Tensor index, int axis) {
        Tensor front = front(base, axis), update = front(value, axis);
        return unfront(front.scatterNd(index.reshape(1, 1), update), axis);
    }
    private static Tensor front(Tensor value, int axis) {
        if (axis == 0) return value;
        int[] axes = new int[value.descriptor().shape().rank()]; axes[0] = axis;
        for (int i = 0, j = 1; i < axes.length; i++) if (i != axis) axes[j++] = i;
        return value.permute(axes);
    }
    private static Tensor unfront(Tensor value, int axis) {
        if (axis == 0) return value;
        int[] axes = new int[value.descriptor().shape().rank()];
        for (int i = 0; i < axes.length; i++) axes[i] = i == axis ? 0 : i < axis ? i + 1 : i;
        return value.permute(axes);
    }
    private static boolean pointwise(Operation op) {
        return op instanceof ElementwiseOperation || op instanceof Operation.Add || op instanceof Operation.Sub
                || op instanceof Operation.Mul || op instanceof Operation.Div || op instanceof Operation.Neg
                || op instanceof Operation.Reciprocal || op instanceof Operation.Exp || op instanceof Operation.Log
                || op instanceof Operation.Sqrt || op instanceof Operation.Cast;
    }
    private static boolean vectorSafe(Operation op) {
        return op instanceof IndexOperation || op instanceof SpatialOperation || op instanceof LinearOperation
                || op instanceof Operation.Reshape || op instanceof Operation.Expand || op instanceof Operation.SumToShape
                || op instanceof Operation.Sum || op instanceof Operation.ExpandDims || op instanceof Operation.Squeeze
                || op instanceof ReductionOperation;
    }

    static List<Tensor> guard(Tensor predicate, List<Tensor> inputs,
            java.util.function.Function<List<Tensor>, List<Tensor>> expression, List<TensorDescriptor> outputs) {
        List<Tensor> yes = formals(inputs), no = formals(inputs);
        List<Tensor> zeros = outputs.stream().map(WhileVjpRules::zero).toList();
        return ClosedVjp.conditional(predicate, inputs, FunctionBody.recomputing(yes, expression.apply(yes)), FunctionBody.recomputing(no, zeros));
    }
}
