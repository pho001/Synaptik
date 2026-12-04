package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class StructuredExpressionTest {
    private static Tensor input(Shape shape) { return Tensor.input(DataType.FLOAT32, shape); }
    @Test void preservesExplicitRngWordsAndCanonicalDropoutSiblings() {
        GraphRngState state = GraphRngState.initial(Long.MIN_VALUE, -1);
        Tensor x = input(Shape.of(0, 4));
        DropoutResult result = x.dropout(-0.0, state);
        TensorProducer p = result.output().provenance().orElseThrow().producer();
        assertEquals(3, p.outputs().size()); assertSame(result.output(), p.output(0));
        assertEquals(DataType.BOOL, p.output(1).descriptor().dataType());
        assertEquals(StructuredInference.state(), p.output(2).descriptor());
        assertEquals(new StructuredOperation.RngState(Long.MIN_VALUE, -1), p.inputs().get(1).provenance().orElseThrow().producer().operation());
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(((StructuredOperation.Dropout) p.operation()).probability()));
        TensorProducer next = x.dropout(.25, result.nextState()).output().provenance().orElseThrow().producer();
        assertSame(p.output(2), next.inputs().get(1));
        assertThrows(IllegalArgumentException.class, () -> Tensor.input(DataType.INT64, Shape.scalar()).dropout(Double.NaN, null));
        assertThrows(IllegalArgumentException.class, () -> x.dropout(1, null));
    }
    @Test void snapshotsBodyAndKeepsEmptyCarryAndRepeatedEmissionSlots() {
        Tensor step = input(Shape.of(2)); Tensor root = step.mul(step);
        var roots = new ArrayList<>(List.of(root, root));
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), roots); roots.clear();
        ScanResult result = Scan.apply(List.of(), List.of(input(Shape.of(7, 2))), List.of(), body, true);
        assertTrue(result.finalCarry().isEmpty()); assertEquals(2, result.outputs().size());
        assertNotSame(result.outputs().get(0), result.outputs().get(1));
        TensorProducer producer = result.outputs().getFirst().provenance().orElseThrow().producer();
        assertSame(body, ((StructuredOperation.Scan) producer.operation()).body());
        assertEquals(Shape.of(7, 2), result.outputs().getFirst().descriptor().shape());
        assertThrows(UnsupportedOperationException.class, () -> result.outputs().clear());
    }
    @Test void preservesNamedBatchAndLengthControlWithoutBindingIt() {
        Dimension batch = new DynamicDimension("B"); Shape row = Shape.ofDimensions(batch, new StaticDimension(3));
        Tensor carry = input(row), step = input(row), next = carry.add(step);
        ScanBody body = new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of(next));
        Tensor sequence = input(Shape.ofDimensions(new StaticDimension(4), batch, new StaticDimension(3)));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(batch));
        ScanResult result = Scan.apply(List.of(input(row)), List.of(sequence), List.of(), lengths, 1, List.of(OptionalInt.of(0)), body, true);
        assertEquals(sequence.descriptor(), result.outputs().getFirst().descriptor());
        assertSame(lengths, result.finalCarry().getFirst().provenance().orElseThrow().producer().inputs().getLast());
        assertEquals(sequence.descriptor(), result.outputs().getFirst().sum().backward().get(sequence).descriptor());
    }
    @Test void admitsTerminalSharedAccumulatorButRejectsSharedFeedback() {
        Tensor step = input(Shape.of(2, 3)), shared = input(Shape.of(3));
        Tensor contribution = step.sum(0); Tensor next = shared.add(contribution);
        ScanBody body = new ScanBody(List.of(shared), List.of(step), List.of(), List.of(next), List.of());
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        ScanResult result = Scan.apply(List.of(input(Shape.of(3))), List.of(input(Shape.of(4, 2, 3))), List.of(), lengths,
                0, List.of(OptionalInt.of(0)), body, false);
        assertEquals(Shape.of(3), result.finalCarry().getFirst().descriptor().shape());
        ScanBody invalid = new ScanBody(List.of(shared), List.of(step), List.of(), List.of(next), List.of(step.add(shared)));
        assertThrows(IllegalArgumentException.class, () -> Scan.apply(List.of(input(Shape.of(3))), List.of(input(Shape.of(4, 2, 3))),
                List.of(), lengths, 0, List.of(OptionalInt.of(0)), invalid, false));
    }
    @Test void rejectsHiddenLeavesAndLexicalEscape() {
        Tensor step = input(Shape.scalar()), hidden = input(Shape.scalar());
        assertThrows(IllegalArgumentException.class, () -> new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(step.add(hidden))));
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(step));
        Tensor output = Scan.apply(List.of(), List.of(input(Shape.of(2))), List.of(), body, false).outputs().getFirst();
        assertThrows(IllegalArgumentException.class, () -> output.sum().add(step).backward());
    }
    @Test void fixedFamiliesRetainPackedShapesAndEveryCanonicalOutput() {
        Tensor x = input(Shape.of(0, 2, 3)), lengths = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor h = input(Shape.of(2, 4)), c = input(Shape.of(2, 4));
        RecurrentScanResult rnn = RecurrentScan.rnn(x, lengths, h, input(Shape.of(4, 3)), input(Shape.of(4, 4)), RecurrentDirection.REVERSE);
        assertEquals(Shape.of(0, 2, 4), rnn.outputs().descriptor().shape());
        RecurrentScanResult gru = RecurrentScan.gru(x, lengths, h, input(Shape.of(12, 3)), input(Shape.of(12, 4)), input(Shape.of(12)), RecurrentDirection.FORWARD);
        assertInstanceOf(StructuredOperation.Gru.class, gru.outputs().provenance().orElseThrow().producer().operation());
        LstmRecurrentScanResult lstm = RecurrentScan.lstm(x, lengths, h, c, input(Shape.of(16, 3)), input(Shape.of(16, 4)), input(Shape.of(16)), RecurrentDirection.REVERSE);
        TensorProducer p = lstm.outputs().provenance().orElseThrow().producer();
        assertSame(lstm.finalHidden(), p.output(1)); assertSame(lstm.finalCell(), p.output(2));
        assertThrows(IllegalArgumentException.class, () -> RecurrentScan.gru(x, lengths, h, input(Shape.of(11, 3)), input(Shape.of(12, 4)), RecurrentDirection.FORWARD));
    }
}
