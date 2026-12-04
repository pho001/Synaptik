package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.GruCell;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;

/**
 * Canonical producer factories for fixed recurrent operation meanings.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRnn"}
 */
public final class RecurrentOps {
    private RecurrentOps() {}
    /**
     * Constructs a canonical RNN sequence producer. Inputs are time-major input [T,B,F], INT64 validLengths [B], initial hidden [B,H], input weight [1*H,F], hidden weight [1*H,H], and optional bias [1*H]. Floating tensors must share dtype and have static shapes; F and H must be positive. Ports are sequence [T,B,H], final hidden [B,H]. Active autocast rules apply.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRnn"}
     * @param inputs ordered recurrent bindings in the layout described above
     * @param direction forward or reverse sequence traversal
     * @return producer with the ordered ports described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static TensorProducer rnn(List<Tensor> inputs, RecurrentDirection direction) {
        return AutocastRules.produce(new StructuredOperation.Rnn(direction), inputs);
    }
    /**
     * Constructs a canonical GRU sequence producer. Inputs are time-major input [T,B,F], INT64 validLengths [B], initial hidden [B,H], input weight [3*H,F], hidden weight [3*H,H], and optional bias [3*H]. Floating tensors must share dtype and have static shapes; F and H must be positive. Ports are sequence [T,B,H], final hidden [B,H]. Active autocast rules apply.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGru"}
     * @param inputs ordered recurrent bindings in the layout described above
     * @param direction forward or reverse sequence traversal
     * @return producer with the ordered ports described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static TensorProducer gru(List<Tensor> inputs, RecurrentDirection direction) {
        return AutocastRules.produce(new StructuredOperation.Gru(direction), inputs);
    }

    /**
     * Evaluates the native reset-after cell in its working dtype. The input projection is
     * already biased and the recurrent weight is in native [3H,H] order. Returns the
     * next carry and emitted value; inactive rows retain their original carry and emit zero.
     */
    public static List<Tensor> gruStep(Tensor previous, Tensor inputProjection, Tensor recurrentWeight, Tensor active) {
        var state = previous.descriptor();
        var shape = state.shape();
        if (!shape.isRanked() || shape.rank() != 2)
            throw new IllegalArgumentException("GRU cell previous state must have rank two");
        long hidden = shape.dimension(1).staticSize().orElseThrow(
                () -> new IllegalArgumentException("GRU cell requires a fixed hidden extent"));
        var width = new StaticDimension(Math.multiplyExact(3, hidden));
        if (hidden == 0 || state.hasLogicalFormat()
                || state.dataType() != DataType.FLOAT32 && state.dataType() != DataType.FLOAT64
                || !inputProjection.descriptor().equals(state.withShape(Shape.ofDimensions(shape.dimension(0), width)))
                || !recurrentWeight.descriptor().equals(state.withShape(Shape.ofDimensions(width, shape.dimension(1))))
                || !active.descriptor().equals(new TensorDescriptor(DataType.BOOL, Shape.ofDimensions(shape.dimension(0), new StaticDimension(1)))))
            throw new IllegalArgumentException("GRU cell requires floating [B,H], [B,3H], [3H,H] in one working dtype and BOOL[B,1]");
        var zero = Tensor.scalar(ScalarValue.zero(previous.descriptor().dataType()));
        var safe = Tensor.where(active, previous, zero);
        var next = GruCell.evaluate(safe, inputProjection, safe.matmul(recurrentWeight.transpose()), hidden).hidden();
        return List.of(Tensor.where(active, next, previous), Tensor.where(active, next, zero));
    }
    /**
     * Constructs a canonical LSTM sequence producer. Inputs are time-major input [T,B,F], INT64 validLengths [B], initial hidden [B,H], initial cell [B,H], input weight [4*H,F], hidden weight [4*H,H], and optional bias [4*H]. Floating tensors must share dtype and have static shapes; F and H must be positive. Ports are sequence [T,B,H], final hidden [B,H], and final cell [B,H]. Active autocast rules apply.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLstm"}
     * @param inputs ordered recurrent bindings in the layout described above
     * @param direction forward or reverse sequence traversal
     * @return producer with the ordered ports described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static TensorProducer lstm(List<Tensor> inputs, RecurrentDirection direction) {
        return AutocastRules.produce(new StructuredOperation.Lstm(direction), inputs);
    }
}
