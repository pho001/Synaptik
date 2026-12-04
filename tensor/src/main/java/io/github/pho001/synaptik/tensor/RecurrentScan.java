package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.ops.RecurrentOps;
import java.util.List;

/**
 * Fixed recurrent meanings represented by a single canonical multioutput producer.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRecurrentResults"}
 */
public final class RecurrentScan {
    private RecurrentScan() {}
    /**
     * Constructs a lazy RNN recurrence without bias.
     * All floating operands share one dtype; shapes are fully static. T denotes time,
     * B batch, F input width and H hidden width. Construction does not execute time.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRnn"}
     *
     * @param input floating time-major sequence [T, B, F], with positive F
     * @param validLengths INT64[B] valid-prefix lengths for each batch row
     * @param initialHidden floating initial hidden state [B, H], with positive H
     * @param inputWeight packed input transform [1*H, F]
     * @param hiddenWeight packed recurrent transform [1*H, H]
     * @param direction forward or reverse time traversal
     * @return sequence [T, B, H] and terminal state expressions
     * @throws NullPointerException if an operand or direction is null
     * @throws IllegalArgumentException if operand shapes or dtypes are incompatible
     */
    public static RecurrentScanResult rnn(Tensor input, Tensor validLengths, Tensor initialHidden,
                                           Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction) {
        var inputs = inputs(false, input, validLengths, initialHidden, inputWeight, hiddenWeight);
        var p = RecurrentOps.rnn(inputs, direction);
        return new RecurrentScanResult(p.output(0), p.output(1));
    }
    /**
     * Constructs a lazy RNN recurrence with a packed bias.
     * All floating operands share one dtype; shapes are fully static. T denotes time,
     * B batch, F input width and H hidden width. Construction does not execute time.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRnn"}
     *
     * @param input floating time-major sequence [T, B, F], with positive F
     * @param validLengths INT64[B] valid-prefix lengths for each batch row
     * @param initialHidden floating initial hidden state [B, H], with positive H
     * @param inputWeight packed input transform [1*H, F]
     * @param hiddenWeight packed recurrent transform [1*H, H]
     * @param bias packed additive gate bias [1*H]
     * @param direction forward or reverse time traversal
     * @return sequence [T, B, H] and terminal state expressions
     * @throws NullPointerException if an operand or direction is null
     * @throws IllegalArgumentException if operand shapes or dtypes are incompatible
     */
    public static RecurrentScanResult rnn(Tensor input, Tensor validLengths, Tensor initialHidden,
                                           Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction) {
        var inputs = inputs(false, input, validLengths, initialHidden, inputWeight, hiddenWeight, bias);
        var p = RecurrentOps.rnn(inputs, direction);
        return new RecurrentScanResult(p.output(0), p.output(1));
    }
    /**
     * Constructs a lazy GRU recurrence without bias.
     * All floating operands share one dtype; shapes are fully static. T denotes time,
     * B batch, F input width and H hidden width. Construction does not execute time.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGru"}
     *
     * @param input floating time-major sequence [T, B, F], with positive F
     * @param validLengths INT64[B] valid-prefix lengths for each batch row
     * @param initialHidden floating initial hidden state [B, H], with positive H
     * @param inputWeight packed input transform [3*H, F]
     * @param hiddenWeight packed recurrent transform [3*H, H]
     * @param direction forward or reverse time traversal
     * @return sequence [T, B, H] and terminal state expressions
     * @throws NullPointerException if an operand or direction is null
     * @throws IllegalArgumentException if operand shapes or dtypes are incompatible
     */
    public static RecurrentScanResult gru(Tensor input, Tensor validLengths, Tensor initialHidden,
                                           Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction) {
        var inputs = inputs(false, input, validLengths, initialHidden, inputWeight, hiddenWeight);
        var p = RecurrentOps.gru(inputs, direction);
        return new RecurrentScanResult(p.output(0), p.output(1));
    }
    /**
     * Constructs a lazy GRU recurrence with a packed bias.
     * All floating operands share one dtype; shapes are fully static. T denotes time,
     * B batch, F input width and H hidden width. Construction does not execute time.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGru"}
     *
     * @param input floating time-major sequence [T, B, F], with positive F
     * @param validLengths INT64[B] valid-prefix lengths for each batch row
     * @param initialHidden floating initial hidden state [B, H], with positive H
     * @param inputWeight packed input transform [3*H, F]
     * @param hiddenWeight packed recurrent transform [3*H, H]
     * @param bias packed additive gate bias [3*H]
     * @param direction forward or reverse time traversal
     * @return sequence [T, B, H] and terminal state expressions
     * @throws NullPointerException if an operand or direction is null
     * @throws IllegalArgumentException if operand shapes or dtypes are incompatible
     */
    public static RecurrentScanResult gru(Tensor input, Tensor validLengths, Tensor initialHidden,
                                           Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction) {
        var inputs = inputs(false, input, validLengths, initialHidden, inputWeight, hiddenWeight, bias);
        var p = RecurrentOps.gru(inputs, direction);
        return new RecurrentScanResult(p.output(0), p.output(1));
    }
    /**
     * Constructs a lazy LSTM recurrence without bias.
     * All floating operands share one dtype; shapes are fully static. T denotes time,
     * B batch, F input width and H hidden width. Construction does not execute time.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLstm"}
     *
     * @param input floating time-major sequence [T, B, F], with positive F
     * @param validLengths INT64[B] valid-prefix lengths for each batch row
     * @param initialHidden floating initial hidden state [B, H], with positive H
     * @param initialCell initial cell state [B, H], matching the hidden descriptor
     * @param inputWeight packed input transform [4*H, F]
     * @param hiddenWeight packed recurrent transform [4*H, H]
     * @param direction forward or reverse time traversal
     * @return sequence [T, B, H] and terminal state expressions
     * @throws NullPointerException if an operand or direction is null
     * @throws IllegalArgumentException if operand shapes or dtypes are incompatible
     */
    public static LstmRecurrentScanResult lstm(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell,
                                              Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction) {
        var inputs = inputs(true, input, validLengths, initialHidden, initialCell, inputWeight, hiddenWeight);
        var p = RecurrentOps.lstm(inputs, direction);
        return new LstmRecurrentScanResult(p.output(0), p.output(1), p.output(2));
    }
    /**
     * Constructs a lazy LSTM recurrence with a packed bias.
     * All floating operands share one dtype; shapes are fully static. T denotes time,
     * B batch, F input width and H hidden width. Construction does not execute time.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLstm"}
     *
     * @param input floating time-major sequence [T, B, F], with positive F
     * @param validLengths INT64[B] valid-prefix lengths for each batch row
     * @param initialHidden floating initial hidden state [B, H], with positive H
     * @param initialCell initial cell state [B, H], matching the hidden descriptor
     * @param inputWeight packed input transform [4*H, F]
     * @param hiddenWeight packed recurrent transform [4*H, H]
     * @param bias packed additive gate bias [4*H]
     * @param direction forward or reverse time traversal
     * @return sequence [T, B, H] and terminal state expressions
     * @throws NullPointerException if an operand or direction is null
     * @throws IllegalArgumentException if operand shapes or dtypes are incompatible
     */
    public static LstmRecurrentScanResult lstm(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell,
                                              Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction) {
        var inputs = inputs(true, input, validLengths, initialHidden, initialCell, inputWeight, hiddenWeight, bias);
        var p = RecurrentOps.lstm(inputs, direction);
        return new LstmRecurrentScanResult(p.output(0), p.output(1), p.output(2));
    }
    private static List<Tensor> inputs(boolean lstm, Tensor... inputs) {
        for (int i = 0; i < inputs.length; i++) {
            String name = switch (i) {
                case 0 -> "input"; case 1 -> "validLengths"; case 2 -> "initialHidden";
                default -> switch (i - (lstm ? 4 : 3)) {
                    case -1 -> "initialCell"; case 0 -> "inputWeight"; case 1 -> "hiddenWeight"; default -> "bias";
                };
            };
            java.util.Objects.requireNonNull(inputs[i], name);
        }
        return List.of(inputs);
    }
}
