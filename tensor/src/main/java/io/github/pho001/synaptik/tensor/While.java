package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.ops.WhileOps;

import java.util.List;

/**
 * Dynamic pre-test loops. Construction neither executes nor unrolls either template.
 * Reverse mode holds discrete stopping decisions fixed and rematerializes the primal
 * trajectory with ordinary nested loops: O(T²) body work and iteration-independent tape
 * storage. Generated reverse loops themselves support further differentiation.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportWhile"}
 *
 */
public final class While {
    private While() {}

    /**
     * Builds a pre-test loop with explicit invariant operands.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportWhile"}
     * @param initialCarry initial loop-carried values
     * @param invariants unchanged values passed after carry to both templates
     * @param condition closed template returning one Boolean scalar
     * @param body closed template returning descriptor-identical next carry
     * @return final carry expressions in input order
     * @throws IllegalArgumentException if template descriptors are incompatible
     */
    public static List<Tensor> apply(List<Tensor> initialCarry, List<Tensor> invariants,
                                     FunctionBody condition, FunctionBody body) {
        return WhileOps.apply(initialCarry, invariants, condition, body);
    }

    /**
     * Builds a loop whose templates depend only on carry and constants.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportWhile"}
     *
     * @param initialCarry initial loop-carried values
     * @param condition Boolean scalar pre-test over carry formals
     * @param body next-carry template with unchanged descriptors
     * @return final carry expressions in input order
     * @throws IllegalArgumentException if template descriptors are incompatible
     * @see #apply(List, List, FunctionBody, FunctionBody)
     */
    public static List<Tensor> apply(List<Tensor> initialCarry, FunctionBody condition, FunctionBody body) {
        return apply(initialCarry, List.of(), condition, body);
    }
}
