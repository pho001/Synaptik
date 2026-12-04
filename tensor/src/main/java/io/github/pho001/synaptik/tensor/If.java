package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.ops.IfOps;
import java.util.List;

/**
 * Lazy symbolic conditional with explicit operands and descriptor-identical branches.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportIf"}
 */
public final class If {
    private If() {}

    /**
     * Creates a conditional occurrence without evaluating either branch.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportIf"}
     * @param predicate scalar Boolean expression selecting the true branch when true
     * @param operands ordered actual values bound to each branch's formals
     * @param whenTrue closed true branch
     * @param whenFalse closed false branch with matching input and output descriptors
     * @return canonical result ports in branch-output order
     * @throws IllegalArgumentException if predicate or branch descriptors are incompatible
     */
    public static List<Tensor> apply(Tensor predicate, List<Tensor> operands,
                                     FunctionBody whenTrue, FunctionBody whenFalse) {
        return IfOps.apply(predicate, operands, whenTrue, whenFalse);
    }
}
