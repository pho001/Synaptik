package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import java.util.List;
import java.util.Objects;

/**
 * Conditional selection with a Boolean mask and two promoted floating branches.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhere"}
 */
public final class SelectionOps {
    private static final ElementwiseOperation WHERE = new ElementwiseOperation.Where();
    private SelectionOps() {}

    /**
     * Selects the true or false branch independently at each broadcast output position.
     * Floating gradients flow to selected branch values. The result uses promoted numeric precision
     * for numeric operands and BOOL for two Boolean branches.
     * Narrow integer branches must have the same logical format, which the result retains.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhere"}
     * @param condition Boolean mask broadcastable with both branches
     * @param ifTrue numeric or BOOL values selected where condition is true
     * @param ifFalse compatible numeric or BOOL values selected where condition is false
     * @return lazy result expression with the dtype and shape described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or operation metadata violates the requirements above
     * @see Tensor
     */
    public static Tensor where(Tensor condition, Tensor ifTrue, Tensor ifFalse) {
        Objects.requireNonNull(condition, "condition");
        Objects.requireNonNull(ifTrue, "ifTrue");
        Objects.requireNonNull(ifFalse, "ifFalse");
        return new TensorProducer(WHERE, List.of(condition, ifTrue, ifFalse)).output(0);
    }
}
