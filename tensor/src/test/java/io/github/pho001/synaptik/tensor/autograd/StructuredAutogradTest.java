package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class StructuredAutogradTest {
    private static Tensor input(Shape shape) { return Tensor.input(DataType.FLOAT64, shape); }
    @Test void differentiatesJointCarryAndEmissionRootsInOriginalTimeCoordinates() {
        for (boolean reverse : new boolean[] {false, true}) {
            Tensor h = input(Shape.scalar()), x = input(Shape.scalar()), next = h.add(x);
            ScanBody body = new ScanBody(List.of(h), List.of(x), List.of(), List.of(next), List.of(next.mul(next)));
            Tensor initial = input(Shape.scalar()), sequence = input(Shape.of(3));
            ScanResult scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, reverse);
            Tensor loss = scan.outputs().getFirst().sum().add(scan.finalCarry().getFirst());
            Gradients gradients = loss.backward(); Map<Tensor, double[]> values = Map.of(initial, new double[] {2}, sequence, new double[] {1, 2, 3});
            assertArrayEquals(new double[] {reverse ? 146 : 106}, TensorEvaluator.evaluate(loss, values));
            assertArrayEquals(reverse ? new double[] {17, 31, 41} : new double[] {33, 27, 17}, TensorEvaluator.evaluate(gradients.get(sequence), values));
            assertArrayEquals(new double[] {reverse ? 41 : 33}, TensorEvaluator.evaluate(gradients.get(initial), values));
        }
    }
    @Test void accumulatesSharedInvariantContributionsWithoutTimeUnrolling() {
        Tensor h = input(Shape.scalar()), x = input(Shape.scalar()), bias = input(Shape.scalar());
        Tensor next = h.mul(x).add(bias);
        ScanBody body = new ScanBody(List.of(h), List.of(x), List.of(bias), List.of(next), List.of());
        Tensor initial = input(Shape.scalar()), sequence = input(Shape.of(2)), actualBias = input(Shape.scalar());
        Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(actualBias), body, false).finalCarry().getFirst();
        Gradients gradients = loss.backward(); Map<Tensor, double[]> values = Map.of(initial, new double[] {2}, sequence, new double[] {1, 2}, actualBias, new double[] {3});
        assertArrayEquals(new double[] {4, 5}, TensorEvaluator.evaluate(gradients.get(sequence), values));
        assertArrayEquals(new double[] {3}, TensorEvaluator.evaluate(gradients.get(actualBias), values));
        assertArrayEquals(new double[] {2}, TensorEvaluator.evaluate(gradients.get(initial), values));
        assertEquals(2, countScans(gradients.get(sequence)));
    }
    @Test void absentCotangentsDoNotEvaluateSingularArithmetic() {
        Tensor h = input(Shape.scalar()), step = input(Shape.scalar());
        ScanBody body = new ScanBody(List.of(h), List.of(step), List.of(), List.of(h.sqrt()), List.of(h));
        Tensor initial = input(Shape.scalar()), sequence = input(Shape.of(3));
        Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false).outputs().getFirst().sum();
        Tensor gradient = loss.backward().get(initial);
        assertArrayEquals(new double[] {Double.POSITIVE_INFINITY},
                TensorEvaluator.evaluate(gradient, Map.of(initial, new double[] {0}, sequence, new double[] {0, 0, 0})));
    }
    @Test void disconnectedCarryDoesNotCreateNanGradients() {
        Tensor h = input(Shape.scalar()), step = input(Shape.scalar());
        ScanBody body = new ScanBody(List.of(h), List.of(step), List.of(), List.of(h.sqrt()), List.of(step.mul(step)));
        Tensor initial = input(Shape.scalar()), sequence = input(Shape.of(2));
        Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false).outputs().getFirst().sum();
        Gradients gradients = loss.backward();
        Map<Tensor, double[]> values = Map.of(initial, new double[] {-1}, sequence, new double[] {2, 3});
        assertArrayEquals(new double[] {0}, TensorEvaluator.evaluate(gradients.get(initial), values));
        assertArrayEquals(new double[] {4, 6}, TensorEvaluator.evaluate(gradients.get(sequence), values));
    }
    @Test void zeroTimePreservesInitialCotangentAndDoesNotEnterUnsupportedBody() {
        Tensor h = input(Shape.scalar()), x = input(Shape.scalar());
        ScanBody body = new ScanBody(List.of(h), List.of(x), List.of(), List.of(h.relu()), List.of(x));
        Tensor initial = input(Shape.scalar()), sequence = input(Shape.of(0));
        ScanResult result = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, true);
        Gradients gradients = result.finalCarry().getFirst().backward();
        assertArrayEquals(new double[] {1}, TensorEvaluator.evaluate(gradients.get(initial), Map.of()));
        assertEquals(Shape.of(0), gradients.get(sequence).descriptor().shape());
    }
    @Test void dropoutUsesSavedMaskAndFloat32LowPrecisionWorkingDivision() {
        Tensor input = Tensor.input(DataType.FLOAT16, Shape.of(2));
        Tensor output = input.dropout(.25, GraphRngState.initial(4, 5)).output();
        TensorProducer forward = output.provenance().orElseThrow().producer();
        Tensor gradient = Tensor.input(input.descriptor());
        List<Tensor> contributions = StructuredVjpRules.apply((StructuredOperation) forward.operation(), forward.inputs(), forward.outputs(), 0, gradient);
        assertNull(contributions.get(1));
        TensorProducer where = contributions.getFirst().provenance().orElseThrow().producer();
        assertSame(forward.output(1), where.inputs().getFirst());
        Tensor narrowed = where.inputs().get(1);
        assertInstanceOf(Operation.Cast.class, narrowed.provenance().orElseThrow().producer().operation());
        Tensor divided = narrowed.provenance().orElseThrow().producer().inputs().getFirst();
        assertEquals(DataType.FLOAT32, divided.descriptor().dataType());
        assertInstanceOf(Operation.Div.class, divided.provenance().orElseThrow().producer().operation());
    }
    @Test void dynamicDropoutVjpSharesTheForwardMaskAndWiderRatioPrecision() {
        Tensor data = Tensor.input(DataType.FLOAT16, Shape.of(2));
        Tensor ratio = input(Shape.scalar());
        Tensor mode = Tensor.input(DataType.BOOL, Shape.scalar());
        Tensor state = Tensor.input(StructuredInference.state());
        var dropout = RandomOps.dropoutWithMode(data, ratio, mode, GraphRngState.fromTensor(state), Optional.empty());
        var forward = dropout.output().provenance().orElseThrow().producer();
        var operation = (StructuredOperation) forward.operation();
        assertSame(dropout.mask(), forward.output(1));
        assertSame(dropout.nextState().tensor(), forward.output(2));
        assertEquals(new TensorDescriptor(DataType.BOOL, data.descriptor().shape()), dropout.mask().descriptor());
        Tensor seed = Tensor.input(data.descriptor());

        Gradients derivatives = Autograd.vjp(dropout.output(), seed);
        assertArrayEquals(new double[] {0}, TensorEvaluator.evaluate(derivatives.get(ratio), Map.of()));
        TensorProducer select = derivatives.get(data).provenance().orElseThrow().producer();
        assertSame(seed, select.inputs().get(2));
        Tensor active = select.inputs().getFirst();
        assertSame(mode, active.provenance().orElseThrow().producer().inputs().getFirst());
        TensorProducer narrow = select.inputs().get(1).provenance().orElseThrow().producer();
        TensorProducer masked = narrow.inputs().getFirst().provenance().orElseThrow().producer();
        assertSame(forward.output(1), masked.inputs().getFirst());
        Tensor scaled = masked.inputs().get(1);
        assertEquals(DataType.FLOAT64, scaled.descriptor().dataType());
        TensorProducer division = scaled.provenance().orElseThrow().producer();
        assertInstanceOf(Operation.Div.class, division.operation());
        TensorProducer denominator = division.inputs().get(1).provenance().orElseThrow().producer();
        TensorProducer safeRatio = denominator.inputs().get(1).provenance().orElseThrow().producer();
        assertSame(active, safeRatio.inputs().getFirst());
        assertSame(ratio, safeRatio.inputs().get(1));
        for (int slot = 1; slot < forward.outputs().size(); slot++)
            assertEquals(Collections.nCopies(4, null),
                    StructuredVjpRules.apply(operation, forward.inputs(), forward.outputs(), slot, seed));
    }
    @Test void recurrentGradientsAreScopedLoopsRatherThanOpaqueBackwardOperations() {
        Tensor x = input(Shape.of(3, 2, 3)), lengths = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor h = input(Shape.of(2, 4)), w = input(Shape.of(4, 3)), u = input(Shape.of(4, 4));
        RecurrentScanResult result = RecurrentScan.rnn(x, lengths, h, w, u, RecurrentDirection.REVERSE);
        Tensor derivative = result.outputs().sum().add(result.finalHidden().sum()).backward().get(w);
        assertEquals(w.descriptor(), derivative.descriptor());
        assertTrue(countScans(derivative) >= 2);
    }
    @Test void packedGruAndNarrowedLstmRecipesHaveInputAlignedGradients() {
        for (DataType type : List.of(DataType.FLOAT64, DataType.FLOAT16)) {
            Tensor x = Tensor.input(type, Shape.of(2, 1, 2));
            Tensor lengths = Tensor.input(DataType.INT64, Shape.of(1));
            Tensor h = Tensor.input(type, Shape.of(1, 3)), c = Tensor.input(type, Shape.of(1, 3));
            Tensor gruWeight = Tensor.input(type, Shape.of(9, 2)), gruHidden = Tensor.input(type, Shape.of(9, 3));
            RecurrentScanResult gru = RecurrentScan.gru(x, lengths, h, gruWeight, gruHidden,
                    Tensor.input(type, Shape.of(9)), RecurrentDirection.FORWARD);
            assertEquals(gruWeight.descriptor(), gru.outputs().sum().backward().get(gruWeight).descriptor());
            Tensor weight = Tensor.input(type, Shape.of(12, 2)), hiddenWeight = Tensor.input(type, Shape.of(12, 3));
            LstmRecurrentScanResult lstm = RecurrentScan.lstm(x, lengths, h, c, weight, hiddenWeight,
                    Tensor.input(type, Shape.of(12)), RecurrentDirection.REVERSE);
            Gradients gradients = lstm.outputs().sum().add(lstm.finalCell().sum()).backward();
            assertEquals(c.descriptor(), gradients.get(c).descriptor());
            assertEquals(weight.descriptor(), gradients.get(weight).descriptor());
        }
    }
    @Test void fixedRecurrentPositionalViewsPreserveTiedActualRoles() {
        Tensor x = input(Shape.of(2, 2, 2)), tied = input(Shape.of(2, 2));
        RecurrentScanResult result = RecurrentScan.rnn(x, Tensor.input(DataType.INT64, Shape.of(2)), tied,
                tied, input(Shape.of(2, 2)), RecurrentDirection.FORWARD);
        assertEquals(tied.descriptor(), result.outputs().sum().backward().get(tied).descriptor());
    }
    private static int countScans(Tensor root) {
        Set<Tensor> values = Collections.newSetFromMap(new IdentityHashMap<>());
        Set<TensorProducer> producers = Collections.newSetFromMap(new IdentityHashMap<>());
        var pending = new ArrayDeque<Tensor>(); pending.add(root); int count = 0;
        while (!pending.isEmpty()) {
            Tensor value = pending.removeLast(); if (!values.add(value) || value.provenance().isEmpty()) continue;
            TensorProducer p = value.provenance().orElseThrow().producer(); if (!producers.add(p)) continue;
            if (p.operation() instanceof StructuredOperation.Scan) count++;
            pending.addAll(p.inputs());
        }
        return count;
    }
}
