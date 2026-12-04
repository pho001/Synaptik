package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;

import java.util.ArrayList;
import java.util.List;

/** Keeps descriptor-sensitive runtime operations in sync with their actual operands. */
public final class RuntimeRegionBindings {
    private RuntimeRegionBindings() {}

    public static Operation rebind(Operation operation, List<Tensor> inputs) {
        return switch (operation) {
            case StructuredOperation.RuntimeIf branch -> {
                var captures = inputs.subList(1, inputs.size());
                var yes = body(branch.whenTrue(), captures, 0);
                var no = body(branch.whenFalse(), captures, 0);
                yield yes == branch.whenTrue() && no == branch.whenFalse() ? branch : new StructuredOperation.RuntimeIf(yes, no);
            }
            case StructuredOperation.RuntimeLoop loop -> {
                var bound = body(loop.body(), inputs, 2 + loop.carryCount());
                yield bound == loop.body() ? loop
                        : new StructuredOperation.RuntimeLoop(bound, loop.carryCount(), loop.hasLimit(), loop.usesCondition());
            }
            case StructuredOperation.RandomDraw draw when draw.like() -> {
                var shape = inputs.getFirst().descriptor().shape();
                yield shape.equals(draw.shape()) ? draw : new StructuredOperation.RandomDraw(
                        shape, draw.dataType(), draw.normal(), draw.first(), draw.second(), draw.seed(), true);
            }
            default -> operation;
        };
    }

    private static FunctionBody body(FunctionBody body, List<Tensor> inputs, int firstCapture) {
        int changed = firstCapture;
        var signature = body.inputDescriptors();
        while (changed < inputs.size() && inputs.get(changed).descriptor().equals(signature.get(changed))) changed++;
        if (changed == inputs.size()) return body;
        var formals = new ArrayList<Tensor>(inputs.size());
        for (int i = 0; i < inputs.size(); i++)
            formals.add(Tensor.input(i < firstCapture ? signature.get(i) : inputs.get(i).descriptor()));
        return FunctionBody.recomputing(formals, TensorExpressions.inline(body, formals));
    }
}
