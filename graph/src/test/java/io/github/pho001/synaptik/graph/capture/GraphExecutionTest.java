package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.ScanResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class GraphExecutionTest {
    private static Tensor input(long... shape) { return Tensor.input(DataType.FLOAT64, Shape.of(shape)); }
    private static Tensor scalar(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static Tensor predicate() { return Tensor.input(DataType.BOOL, Shape.scalar()); }

    @Test void capturesAutomaticCubicForwardAndFirstDerivative() {
        Tensor x = input(), cubic = x.mul(x).mul(x);
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(cubic, List.of(x)).withInputs(List.of(x)));
        for (double point : new double[] {-2, 0, 1.5}) {
            Map<ValueId, double[]> bindings = bindings(captured, new double[] {point});
            assertScalar(point * point * point, forward(captured, 0, bindings));
            assertScalar(3 * point * point, gradient(captured, 0, bindings));
        }
    }

    @Test void publishesPreparedHigherDerivativesWithoutReinterpretingTheirStage() {
        Tensor x = input(), cubic = x.mul(x).mul(x);
        Gradients first = cubic.backward();
        Tensor firstValue = first.get(x);
        Gradients second = firstValue.backward();
        Gradients third = second.get(x).backward();
        CaptureRequest request = new CaptureRequest(List.of(cubic), List.of(
                new GradientRequest.Prepared(first, List.of(x)),
                new GradientRequest.Prepared(second, List.of(x)),
                new GradientRequest.Prepared(third, List.of(x))), java.util.Optional.of(List.of(x)));
        CapturedGraph captured = GraphCapture.capture(request);
        for (double point : new double[] {-1.5, 2}) {
            Map<ValueId, double[]> bindings = bindings(captured, new double[] {point});
            assertScalar(point * point * point, forward(captured, 0, bindings));
            assertScalar(3 * point * point, gradient(captured, 0, bindings));
            assertScalar(6 * point, gradient(captured, 1, bindings));
            assertScalar(6, gradient(captured, 2, bindings));
        }
        CapturedGraph secondOnly = GraphCapture.capture(CaptureRequest.fromGradients(List.of(firstValue), second, List.of(x))
                .withInputs(List.of(x)));
        assertScalar(12, gradient(secondOnly, 0, bindings(secondOnly, new double[] {2})));
    }

    @Test void matchesFiniteDifferencesThroughShapeTransformsAndBroadcastBiasReduction() {
        Tensor x = input(2, 3), bias = input(3);
        Tensor shifted = x.reshape(3, 2).transpose().add(bias.expandDims(0));
        Tensor loss = shifted.mul(shifted).sum();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(x, bias)).withInputs(List.of(x, bias)));
        double[] values = {-2, .5, 1, 3, -.25, 2}, biases = {.3, -.7, 1.1};
        Map<ValueId, double[]> bindings = bindings(captured, values, biases);
        assertScalar(biasLoss(values, biases), forward(captured, 0, bindings));
        double[][] variables = {values, biases};
        for (int target = 0; target < variables.length; target++) {
            double[] derivative = gradient(captured, target, bindings);
            for (int i = 0; i < derivative.length; i++) {
                double previous = variables[target][i], epsilon = 1e-5;
                variables[target][i] = previous + epsilon;
                double plus = biasLoss(values, biases);
                variables[target][i] = previous - epsilon;
                double minus = biasLoss(values, biases);
                variables[target][i] = previous;
                assertEquals((plus - minus) / (2 * epsilon), derivative[i], 1e-8);
            }
        }
    }

    @Test void keepsInactiveInvalidDomainsAndUnusedConditionalOperandsLazy() {
        Tensor a = input(), unusedA = input(), unusedB = input(), b = input();
        FunctionBody yes = new FunctionBody(List.of(a, unusedA), List.of(a.mul(a)));
        FunctionBody no = new FunctionBody(List.of(unusedB, b), List.of(b.log()));
        Tensor flag = predicate(), x = input(), other = input();
        Tensor output = If.apply(flag, List.of(x, other), yes, no).getFirst();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(output, List.of(x, other))
                .withInputs(List.of(flag, x, other)));
        Map<ValueId, double[]> selectedTrue = bindings(captured, new double[] {1}, new double[] {3});
        assertScalar(9, forward(captured, 0, selectedTrue));
        assertScalar(6, gradient(captured, 0, selectedTrue));
        assertScalar(0, gradient(captured, 1, selectedTrue));
        Map<ValueId, double[]> invalidInactive = bindings(captured, new double[] {1}, new double[] {3}, new double[] {-1});
        assertScalar(9, forward(captured, 0, invalidInactive));
        assertScalar(6, gradient(captured, 0, invalidInactive));
        Map<ValueId, double[]> selectedFalse = new HashMap<>();
        selectedFalse.put(captured.graph().inputs().get(0), new double[] {0});
        selectedFalse.put(captured.graph().inputs().get(2), new double[] {Math.exp(2)});
        assertScalar(2, forward(captured, 0, selectedFalse));
        assertScalar(0, gradient(captured, 0, selectedFalse));
        assertScalar(Math.exp(-2), gradient(captured, 1, selectedFalse));

        int falseResidualSlot = 1 + yes.retainedValues().size();
        Tensor inactiveResidual = output.provenance().orElseThrow().producer().output(falseResidualSlot);
        CapturedGraph residual = GraphCapture.capture(CaptureRequest.forward(List.of(inactiveResidual)).withInputs(List.of(flag, x, other)));
        assertScalar(0, forward(residual, 0, bindings(residual, new double[] {1})));
    }

    @Test void preservesAliasedRegionResultsAndTheSelectedSavedPrimalPorts() {
        Tensor a = input(), b = input(), exp = a.exp(), sqrt = b.sqrt();
        FunctionBody yes = new FunctionBody(List.of(a), List.of(exp, a, exp));
        FunctionBody no = new FunctionBody(List.of(b), List.of(sqrt, b, sqrt));
        Tensor flag = predicate(), x = input();
        List<Tensor> selected = If.apply(flag, List.of(x), yes, no);
        var producer = selected.getFirst().provenance().orElseThrow().producer();
        Tensor trueSaved = producer.output(3), falseSaved = producer.output(4);
        Tensor loss = selected.get(0).add(selected.get(1)).add(selected.get(2));
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(
                List.of(selected.get(0), selected.get(1), selected.get(2), trueSaved, falseSaved, loss), loss, List.of(x))
                .withInputs(List.of(flag, x)));
        double e = Math.exp(-2);
        Map<ValueId, double[]> yesValues = bindings(captured, new double[] {1}, new double[] {-2});
        double[] expectedYes = {e, -2, e, e, 0, 2 * e - 2};
        for (int i = 0; i < expectedYes.length; i++) assertScalar(expectedYes[i], forward(captured, i, yesValues));
        assertScalar(2 * e + 1, gradient(captured, 0, yesValues));
        Map<ValueId, double[]> noValues = bindings(captured, new double[] {0}, new double[] {4});
        double[] expectedNo = {2, 4, 2, 0, 2, 8};
        for (int i = 0; i < expectedNo.length; i++) assertScalar(expectedNo[i], forward(captured, i, noValues));
        assertScalar(1.5, gradient(captured, 0, noValues));
    }

    @Test void bindsTiedConditionalActualsByFormalPosition() {
        Tensor a = input(), b = input(), c = input(), d = input();
        FunctionBody yes = new FunctionBody(List.of(a, b), List.of(a.mul(b), a.add(b)));
        FunctionBody no = new FunctionBody(List.of(c, d), List.of(c.add(d), c.mul(d)));
        Tensor flag = predicate(), tied = input();
        List<Tensor> selected = If.apply(flag, List.of(tied, tied), yes, no);
        Tensor loss = selected.get(0).add(selected.get(1));
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(tied)).withInputs(List.of(flag, tied)));
        for (double branch : new double[] {0, 1}) {
            Map<ValueId, double[]> bindings = bindings(captured, new double[] {branch}, new double[] {3});
            assertScalar(15, forward(captured, 0, bindings));
            assertScalar(8, gradient(captured, 0, bindings));
        }
    }

    @Test void executesWhileAsAPretestWithSimultaneousCarryAndIndependentLocalIds() {
        Tensor ca = input(), cb = input(), ci = input(), cn = input();
        Tensor ba = input(), bb = input(), bi = input(), bn = input();
        FunctionBody condition = new FunctionBody(List.of(ca, cb, ci, cn), List.of(ci.lessThan(cn)));
        FunctionBody body = new FunctionBody(List.of(ba, bb, bi, bn), List.of(bb, ba.add(bb), bi.add(1)));
        Tensor a = input(), b = input(), i = input(), n = input();
        List<Tensor> result = While.apply(List.of(a, b, i), List.of(n), condition, body);
        Tensor combined = result.get(0).mul(100).add(result.get(1).mul(10)).add(result.get(2));
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.forward(List.of(result.get(0), result.get(1), result.get(2), combined))
                .withInputs(List.of(a, b, i, n)));
        Map<ValueId, double[]> finite = bindings(captured, new double[] {2}, new double[] {3}, new double[] {0}, new double[] {4});
        assertScalar(13, forward(captured, 0, finite));
        assertScalar(21, forward(captured, 1, finite));
        assertScalar(4, forward(captured, 2, finite));
        assertScalar(1514, forward(captured, 3, finite));
        Map<ValueId, double[]> zero = bindings(captured, new double[] {2}, new double[] {3}, new double[] {4}, new double[] {4});
        assertScalar(2, forward(captured, 0, zero));
        assertScalar(3, forward(captured, 1, zero));
        assertScalar(4, forward(captured, 2, zero));
    }

    @Test void zeroIterationWhileDoesNotEvaluateItsInvalidBodyOrUnusedInvariant() {
        Tensor c = input(), cu = input(), b = input(), bu = input();
        FunctionBody condition = new FunctionBody(List.of(c, cu), List.of(c.lessThan(scalar(0))));
        FunctionBody body = new FunctionBody(List.of(b, bu), List.of(b.neg().log().add(bu)));
        Tensor initial = input(), unbound = input();
        Tensor result = While.apply(List.of(initial), List.of(unbound), condition, body).getFirst();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(initial, unbound)));
        assertScalar(2, forward(captured, 0, bindings(captured, new double[] {2})));
    }

    @Test void preservesAllValidScanHistoriesAndSelectedCarryAndEmissionGradientsInBothDirections() {
        for (boolean reverse : new boolean[] {false, true}) {
            Tensor h = input(), x = input(), next = h.add(x);
            ScanBody body = new ScanBody(List.of(h), List.of(x), List.of(), List.of(next), List.of(next.mul(next), next));
            Tensor initial = input(), sequence = input(3);
            ScanResult result = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, reverse);
            Tensor carry = result.finalCarry().getFirst(), emitted = result.outputs().getFirst();
            Tensor joint = emitted.sum().add(carry);
            CapturedGraph captured = GraphCapture.capture(new CaptureRequest(
                    List.of(carry, emitted, result.outputs().get(1), joint), List.of(
                    new GradientRequest.Automatic(carry, List.of(initial, sequence)),
                    new GradientRequest.Automatic(emitted.sum(), List.of(initial, sequence)),
                    new GradientRequest.Automatic(joint, List.of(initial, sequence))), java.util.Optional.of(List.of(initial, sequence))));
            Map<ValueId, double[]> bindings = bindings(captured, new double[] {2}, new double[] {1, 2, 3});
            assertScalar(8, forward(captured, 0, bindings));
            assertArrayEquals(reverse ? new double[] {64, 49, 25} : new double[] {9, 25, 64}, forward(captured, 1, bindings));
            assertArrayEquals(reverse ? new double[] {8, 7, 5} : new double[] {3, 5, 8}, forward(captured, 2, bindings));
            assertScalar(reverse ? 146 : 106, forward(captured, 3, bindings));
            assertScalar(1, gradient(captured, 0, bindings));
            assertArrayEquals(new double[] {1, 1, 1}, gradient(captured, 1, bindings));
            assertScalar(reverse ? 40 : 32, gradient(captured, 2, bindings));
            assertArrayEquals(reverse ? new double[] {16, 30, 40} : new double[] {32, 26, 16}, gradient(captured, 3, bindings));
            assertScalar(reverse ? 41 : 33, gradient(captured, 4, bindings));
            assertArrayEquals(reverse ? new double[] {17, 31, 41} : new double[] {33, 27, 17}, gradient(captured, 5, bindings));
        }
    }

    @Test void accumulatesScanInvariantContributionsWithoutConfusingThemWithPresenceChannels() {
        Tensor h = input(), x = input(), bias = input();
        ScanBody body = new ScanBody(List.of(h), List.of(x), List.of(bias), List.of(h.mul(x).add(bias)), List.of());
        Tensor initial = input(), sequence = input(2), actualBias = input();
        Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(actualBias), body, false).finalCarry().getFirst();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(sequence, actualBias, initial))
                .withInputs(List.of(initial, sequence, actualBias)));
        Map<ValueId, double[]> bindings = bindings(captured, new double[] {2}, new double[] {1, 2}, new double[] {3});
        assertScalar(13, forward(captured, 0, bindings));
        assertArrayEquals(new double[] {4, 5}, gradient(captured, 0, bindings));
        assertScalar(3, gradient(captured, 1, bindings));
        assertScalar(2, gradient(captured, 2, bindings));
    }

    @Test void distinguishesAbsentScanCotangentsFromPresentNumericalZeroAtSingularPrimals() {
        for (boolean reverse : new boolean[] {false, true}) {
            Tensor h = input(), step = input();
            ScanBody body = new ScanBody(List.of(h), List.of(step), List.of(), List.of(h.sqrt()), List.of(h));
            Tensor initial = input(), sequence = input(3);
            Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, reverse).outputs().getFirst().sum();
            CapturedGraph captured = GraphCapture.capture(new CaptureRequest(List.of(loss), List.of(
                    new GradientRequest.Automatic(loss, List.of(initial)),
                    new GradientRequest.Automatic(loss.mul(0), List.of(initial))), java.util.Optional.of(List.of(initial, sequence))));
            Map<ValueId, double[]> bindings = bindings(captured, new double[] {0}, new double[] {0, 0, 0});
            assertScalar(0, forward(captured, 0, bindings));
            assertEquals(Double.POSITIVE_INFINITY, gradient(captured, 0, bindings)[0]);
            assertTrue(Double.isNaN(gradient(captured, 1, bindings)[0]));
        }
    }

    @Test void disconnectedScanCarryDoesNotContaminateEmissionDerivativesWithNan() {
        Tensor h = input(), step = input();
        ScanBody body = new ScanBody(List.of(h), List.of(step), List.of(), List.of(h.sqrt()), List.of(step.mul(step)));
        Tensor initial = input(), sequence = input(2);
        Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false).outputs().getFirst().sum();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(initial, sequence)).withInputs(List.of(initial, sequence)));
        Map<ValueId, double[]> bindings = bindings(captured, new double[] {-1}, new double[] {2, 3});
        assertScalar(13, forward(captured, 0, bindings));
        assertScalar(0, gradient(captured, 0, bindings));
        assertArrayEquals(new double[] {4, 6}, gradient(captured, 1, bindings));
    }

    @Test void executesConditionalScanRegionsAndTheirSelectedGradientsLexically() {
        Tensor step = input(), flag = predicate(), a = input(), b = input();
        Tensor selected = If.apply(flag, List.of(step),
                new FunctionBody(List.of(a), List.of(a.mul(a))),
                new FunctionBody(List.of(b), List.of(b.neg()))).getFirst();
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(flag), List.of(), List.of(selected));
        Tensor sequence = input(2), actualFlag = predicate();
        Tensor loss = Scan.apply(List.of(), List.of(sequence), List.of(actualFlag), body, false).outputs().getFirst().sum();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(sequence))
                .withInputs(List.of(sequence, actualFlag)));
        Map<ValueId, double[]> yes = bindings(captured, new double[] {-2, 3}, new double[] {1});
        assertScalar(13, forward(captured, 0, yes));
        assertArrayEquals(new double[] {-4, 6}, gradient(captured, 0, yes));
        Map<ValueId, double[]> no = bindings(captured, new double[] {-2, 3}, new double[] {0});
        assertScalar(-1, forward(captured, 0, no));
        assertArrayEquals(new double[] {-1, -1}, gradient(captured, 0, no));
    }

    @Test void zeroTimeScanPreservesCarryAndHasEmptyHistoriesAndSequenceDerivatives() {
        Tensor h = input(), step = input();
        ScanBody body = new ScanBody(List.of(h), List.of(step), List.of(), List.of(h.log()), List.of(h.mul(step)));
        Tensor initial = input(), sequence = input(0);
        ScanResult result = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, true);
        Tensor carry = result.finalCarry().getFirst(), emitted = result.outputs().getFirst();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(List.of(carry, emitted), carry, List.of(initial, sequence))
                .withInputs(List.of(initial, sequence)));
        Map<ValueId, double[]> bindings = bindings(captured, new double[] {-2}, new double[0]);
        assertScalar(-2, forward(captured, 0, bindings));
        assertArrayEquals(new double[0], forward(captured, 1, bindings));
        assertScalar(1, gradient(captured, 0, bindings));
        assertArrayEquals(new double[0], gradient(captured, 1, bindings));
    }

    private static double biasLoss(double[] values, double[] bias) {
        double result = 0;
        for (int i = 0; i < values.length; i++) {
            double shifted = values[i] + bias[i / 2];
            result += shifted * shifted;
        }
        return result;
    }

    private static Map<ValueId, double[]> bindings(CapturedGraph graph, double[]... values) {
        Map<ValueId, double[]> bindings = new HashMap<>();
        for (int i = 0; i < values.length; i++) bindings.put(graph.graph().inputs().get(i), values[i]);
        return bindings;
    }

    private static double[] forward(CapturedGraph graph, int index, Map<ValueId, double[]> bindings) {
        return GraphEvaluator.evaluate(graph.graph(), graph.forwardOutputs().get(index), bindings);
    }

    private static double[] gradient(CapturedGraph graph, int index, Map<ValueId, double[]> bindings) {
        return GraphEvaluator.evaluate(graph.graph(), graph.gradients().get(index).value(), bindings);
    }

    private static void assertScalar(double expected, double[] actual) {
        assertEquals(1, actual.length);
        assertEquals(expected, actual[0], 1e-10);
    }
}
