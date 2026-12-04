package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.StructuredScopes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.ArrayList;
import java.util.List;

/**
 * The shared validated producer-construction path for conditionals.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIfOpsApply"}
 */
public final class IfOps {
    private IfOps() {}

    /**
     * Binds a lazy structured conditional. Both branches must accept the same operand descriptors and return compatible ordered outputs. Only the selected branch executes; returned user outputs exclude internal retained ports. Scope validation rejects escaping or improperly bound formals.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIfOpsApply"}
     * @param predicate scalar Boolean condition evaluated at execution
     * @param operands ordered actual bindings shared by both branch bodies
     * @param whenTrue captured body selected when predicate is true
     * @param whenFalse captured body selected when predicate is false
     * @return immutable ordered output expressions
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static List<Tensor> apply(Tensor predicate, List<Tensor> operands,
                                     FunctionBody whenTrue, FunctionBody whenFalse) {
        var inputs = new ArrayList<Tensor>();
        inputs.add(predicate);
        inputs.addAll(List.copyOf(operands));
        var producer = new TensorProducer(new StructuredOperation.If(whenTrue, whenFalse), inputs);
        StructuredScopes.validate(producer.outputs());
        return List.copyOf(producer.outputs().subList(0, whenTrue.outputs().size()));
    }
}
