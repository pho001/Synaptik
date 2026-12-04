package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.StructuredScopes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;

import java.util.ArrayList;
import java.util.List;

/**
 * The validated producer-construction path for dynamic loops.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhileOpsApply"}
 */
public final class WhileOps {
    private WhileOps() {}

    /**
     * Binds a dynamic structured loop with carried tensors and immutable invariants. Condition is evaluated before each iteration; body outputs must preserve carry descriptors. Returns final carry in order, without executing the loop during construction. Scope validation checks captured formals.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhileOpsApply"}
     * @param initialCarry ordered initial carried tensors matching body carry descriptors
     * @param invariants ordered loop-invariant bindings matching body formals
     * @param condition captured loop condition returning a scalar Boolean
     * @param body captured body with explicit formals and validated output descriptors
     * @return immutable ordered output expressions
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static List<Tensor> apply(List<Tensor> initialCarry, List<Tensor> invariants,
                                     FunctionBody condition, FunctionBody body) {
        initialCarry = List.copyOf(initialCarry);
        invariants = List.copyOf(invariants);
        var operation = new StructuredOperation.While(condition, body, initialCarry.size());
        var inputs = new ArrayList<>(initialCarry);
        inputs.addAll(invariants);
        List<Tensor> outputs = new TensorProducer(operation, inputs).outputs();
        StructuredScopes.validate(outputs);
        return outputs;
    }
}
