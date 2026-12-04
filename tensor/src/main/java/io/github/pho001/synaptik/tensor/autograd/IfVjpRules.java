package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;

import static io.github.pho001.synaptik.tensor.autograd.WhileVjpRules.zeroCotangent;

/** Lazy ordinary conditionals whose local reverse rules bind canonical saved primals. */
final class IfVjpRules {
    private IfVjpRules() {}

    static List<Tensor> apply(StructuredOperation.If operation, List<Tensor> inputs,
                              List<Tensor> outputs, List<Tensor> gradients) {
        Tensor[] result = new Tensor[inputs.size()];
        var seeded = new ArrayList<Integer>();
        for (int i = 0; i < gradients.size(); i++)
            if (gradients.get(i) != null && outputs.get(i).descriptor().dataType().isFloating()) seeded.add(i);
        if (seeded.isEmpty()) return Arrays.asList(result);
        int publicCount = operation.whenTrue().outputs().size();
        // Bind this forward occurrence's residuals once, then transpose all live output ports together.
        var actuals = new ArrayList<>(inputs.subList(1, inputs.size()));
        actuals.addAll(outputs.subList(publicCount, outputs.size()));
        int seedStart = actuals.size();
        for (int slot : seeded) actuals.add(gradients.get(slot));
        Branch whenTrue = reverse(operation.whenTrue(), actuals, 0, publicCount, seeded, seedStart);
        Branch whenFalse = reverse(operation.whenFalse(), actuals, operation.whenTrue().retainedValues().size(),
                publicCount, seeded, seedStart);
        var positions = new ArrayList<Integer>();
        var trueOutputs = new ArrayList<Tensor>();
        var falseOutputs = new ArrayList<Tensor>();
        for (int i = 1; i < inputs.size(); i++) {
            Tensor a = whenTrue.contributions().get(i - 1), b = whenFalse.contributions().get(i - 1);
            if (a == null && b == null) continue;
            positions.add(i);
            trueOutputs.add(a == null ? zeroCotangent(whenTrue.formals().get(i - 1)) : a);
            falseOutputs.add(b == null ? zeroCotangent(whenFalse.formals().get(i - 1)) : b);
        }
        if (positions.isEmpty()) return Arrays.asList(result);
        List<Tensor> selected = If.apply(inputs.getFirst(), actuals,
                FunctionBody.recomputing(whenTrue.formals(), trueOutputs),
                FunctionBody.recomputing(whenFalse.formals(), falseOutputs));
        for (int i = 0; i < positions.size(); i++) result[positions.get(i)] = selected.get(i);
        return Arrays.asList(result);
    }

    private static Branch reverse(FunctionBody body, List<Tensor> actuals, int residualOffset,
                                  int publicCount, List<Integer> seeded, int seedStart) {
        List<Tensor> formals = actuals.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var primal = new IdentityHashMap<Tensor, Tensor>();
        var cotangents = new IdentityHashMap<Tensor, Tensor>();
        int operandCount = body.formals().size();
        for (int i = 0; i < operandCount; i++) primal.put(body.formals().get(i), formals.get(i));
        if (body.retainedValues().isEmpty())
            primal.putAll(ClosedVjp.bind(body, formals.subList(0, operandCount)));
        for (int i = 0; i < body.retainedValues().size(); i++)
            primal.put(body.retainedValues().get(i), formals.get(operandCount + residualOffset + i));
        for (int i = 0; i < seeded.size(); i++) {
            int slot = seeded.get(i);
            int retained = slot - publicCount - residualOffset;
            Tensor root = slot < publicCount ? body.outputs().get(slot)
                    : retained >= 0 && retained < body.retainedValues().size() ? body.retainedValues().get(retained) : null;
            if (root != null) cotangents.merge(root, formals.get(seedStart + i), Tensor::add);
        }
        var context = new VjpContext();
        for (var producer : body.producers().reversed()) {
            List<Tensor> contributions = VjpDispatcher.applyJoint(producer.operation(),
                    producer.inputs().stream().map(primal::get).toList(),
                    producer.outputs().stream().map(primal::get).toList(),
                    producer.outputs().stream().map(cotangents::get).toList(), context);
            for (int i = 0; i < contributions.size(); i++) {
                Tensor contribution = contributions.get(i);
                if (contribution != null) cotangents.merge(producer.inputs().get(i), contribution, Tensor::add);
            }
        }
        var contributions = new ArrayList<Tensor>();
        for (Tensor formal : body.formals())
            contributions.add(formal.descriptor().dataType().isFloating() && cotangents.get(formal) != null
                    ? context.bind(cotangents.get(formal)) : null);
        return new Branch(formals, contributions);
    }

    private record Branch(List<Tensor> formals, List<Tensor> contributions) {}
}
