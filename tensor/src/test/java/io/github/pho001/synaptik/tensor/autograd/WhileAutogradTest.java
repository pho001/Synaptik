package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class WhileAutogradTest {
    private static Tensor floating() { return Tensor.input(DataType.FLOAT64, Shape.scalar()); }
    private static Tensor integer() { return Tensor.input(DataType.INT32, Shape.scalar()); }
    private static Tensor bool() { return Tensor.input(DataType.BOOL, Shape.scalar()); }
    private static Tensor number(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static Tensor count(int value) { return Tensor.scalar(ScalarValue.int32(value)); }

    @Test void zeroIterationsPreserveRawBitsAndNeverEvaluateBodyOnlyUnboundInvariant() {
        Tensor c = Tensor.input(DataType.FLOAT64, Shape.of(3)), ci = floating();
        FunctionBody condition = new FunctionBody(List.of(c, ci), List.of(Tensor.scalar(ScalarValue.bool(false))));
        Tensor b = Tensor.input(c.descriptor()), bi = floating();
        FunctionBody body = new FunctionBody(List.of(b, bi), List.of(b.sqrt().add(bi)));
        Tensor initial = Tensor.input(c.descriptor()), unbound = floating();
        Tensor output = While.apply(List.of(initial), List.of(unbound), condition, body).getFirst();
        double[] values = {-0.0, Double.longBitsToDouble(0x7ff8000000000042L), -1};
        double[] result = TensorEvaluator.evaluate(output, Map.of(initial, values));
        for (int i = 0; i < values.length; i++) {
            assertEquals(Double.doubleToRawLongBits(values[i]), Double.doubleToRawLongBits(result[i]));
        }
    }

    @Test void runtimeBindingsControlIterationCountForIntegerFloatingAndBooleanCarry() {
        Tensor ci = integer(), cx = floating(), cb = bool(), cn = integer(), cd = floating();
        FunctionBody condition = new FunctionBody(List.of(ci, cx, cb, cn, cd), List.of(ci.lessThan(cn)));
        Tensor bi = integer(), bx = floating(), bb = bool(), bn = integer(), bd = floating();
        FunctionBody body = new FunctionBody(List.of(bi, bx, bb, bn, bd),
                List.of(bi.add(count(1)), bx.add(bd), bb.logicalNot()));
        Tensor i = integer(), x = floating(), flag = bool(), n = integer(), delta = floating();
        List<Tensor> outputs = While.apply(List.of(i, x, flag), List.of(n, delta), condition, body);
        for (int limit : new int[] {0, 1, 4, 7}) {
            Map<Tensor, double[]> values = Map.of(i, new double[] {0}, x, new double[] {2},
                    flag, new double[] {1}, n, new double[] {limit}, delta, new double[] {.5});
            assertArrayEquals(new double[] {limit}, TensorEvaluator.evaluate(outputs.get(0), values));
            assertArrayEquals(new double[] {2 + .5 * limit}, TensorEvaluator.evaluate(outputs.get(1), values));
            assertArrayEquals(new double[] {limit % 2 == 0 ? 1 : 0}, TensorEvaluator.evaluate(outputs.get(2), values));
        }
    }

    @Test void tupleSwapsReadOnlyPreviousIterationCarry() {
        Tensor ci = integer(), ca = floating(), cb = floating();
        FunctionBody condition = new FunctionBody(List.of(ci, ca, cb), List.of(ci.lessThan(count(3))));
        Tensor bi = integer(), ba = floating(), bb = floating();
        FunctionBody body = new FunctionBody(List.of(bi, ba, bb), List.of(bi.add(count(1)), bb, ba));
        Tensor i = integer(), a = floating(), b = floating();
        List<Tensor> outputs = While.apply(List.of(i, a, b), condition, body);
        Map<Tensor, double[]> values = Map.of(i, new double[] {0}, a, new double[] {2}, b, new double[] {9});
        assertArrayEquals(new double[] {9}, TensorEvaluator.evaluate(outputs.get(1), values));
        assertArrayEquals(new double[] {2}, TensorEvaluator.evaluate(outputs.get(2), values));
    }

    @Test void whileBodyNestsLazyIfAndScanWithFreshIterationBindings() {
        Tensor ci = integer(), cx = floating(), cs = Tensor.input(DataType.FLOAT64, Shape.of(2));
        FunctionBody condition = new FunctionBody(List.of(ci, cx, cs), List.of(ci.lessThan(count(2))));
        Tensor bi = integer(), bx = floating(), bs = Tensor.input(cs.descriptor());
        Tensor carry = floating(), step = floating();
        ScanBody scanBody = new ScanBody(List.of(carry), List.of(step), List.of(), List.of(carry.add(step)), List.of());
        Tensor scanned = Scan.apply(List.of(bx), List.of(bs), List.of(), scanBody, false).finalCarry().getFirst();
        Tensor t = floating(), f = floating();
        Tensor selected = If.apply(bi.lessThan(count(1)), List.of(scanned),
                new FunctionBody(List.of(t), List.of(t.mul(number(2)))),
                new FunctionBody(List.of(f), List.of(f.add(number(1))))).getFirst();
        FunctionBody body = new FunctionBody(List.of(bi, bx, bs), List.of(bi.add(count(1)), selected));
        Tensor i = integer(), x = floating(), sequence = Tensor.input(cs.descriptor());
        Tensor output = While.apply(List.of(i, x), List.of(sequence), condition, body).get(1);
        assertArrayEquals(new double[] {12}, TensorEvaluator.evaluate(output,
                Map.of(i, new double[] {0}, x, new double[] {1}, sequence, new double[] {1, 2})));
    }

    @Test void ifAndScanBodiesCanInvokeWhileWithIndependentLexicalScopes() {
        Tensor t = floating(), f = floating(), x = floating(), choose = bool();
        Tensor branchLoop = incrementUntil(t, number(3));
        Tensor selected = If.apply(choose, List.of(x), new FunctionBody(List.of(t), List.of(branchLoop)),
                new FunctionBody(List.of(f), List.of(f))).getFirst();
        assertArrayEquals(new double[] {3}, TensorEvaluator.evaluate(selected,
                Map.of(x, new double[] {1}, choose, new double[] {1})));
        Tensor carry = floating(), step = floating();
        Tensor advanced = incrementUntil(carry, step);
        ScanBody body = new ScanBody(List.of(carry), List.of(step), List.of(), List.of(advanced), List.of());
        Tensor initial = floating(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor output = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false).finalCarry().getFirst();
        assertArrayEquals(new double[] {4}, TensorEvaluator.evaluate(output,
                Map.of(initial, new double[] {0}, sequence, new double[] {2, 4})));
    }

    @Test void reverseModeHoldsTheDiscreteStoppingBoundaryFixed() {
        Tensor initial = floating(), bound = floating();
        Tensor output = incrementUntil(initial, bound);
        var gradients = output.backward();
        Map<Tensor, double[]> values = Map.of(initial, new double[] {1.5}, bound, new double[] {4});
        assertArrayEquals(new double[] {1}, TensorEvaluator.evaluate(gradients.get(initial), values));
        assertArrayEquals(new double[] {0}, TensorEvaluator.evaluate(gradients.get(bound), values));
        assertArrayEquals(new double[] {0}, TensorEvaluator.evaluate(gradients.get(initial).backward().get(initial), values));
    }

    @Test void constantFalseWhilePreservesTheIncomingCotangent() {
        Tensor c = floating(), b = floating(), initial = floating();
        Tensor output = While.apply(List.of(initial),
                new FunctionBody(List.of(c), List.of(Tensor.scalar(ScalarValue.bool(false)))),
                new FunctionBody(List.of(b), List.of(b.sqrt()))).getFirst();
        Tensor first = output.backward().get(initial);
        Map<Tensor, double[]> values = Map.of(initial, new double[] {-2});
        assertArrayEquals(new double[] {1}, TensorEvaluator.evaluate(first, values));
        assertArrayEquals(new double[] {0}, TensorEvaluator.evaluate(first.backward().get(initial), values));
    }

    @Test void integralAndBooleanCastBoundariesRemainOrdinarilyNondifferentiable() {
        for (DataType boundary : List.of(DataType.INT32, DataType.BOOL)) {
            Tensor initial = floating(), output = incrementUntil(initial, number(3));
            Tensor loss = output.cast(boundary).cast(DataType.FLOAT64);
            Tensor gradient = assertDoesNotThrow(() -> loss.backward().get(initial));
            assertArrayEquals(new double[] {0}, TensorEvaluator.evaluate(gradient, Map.of()));
        }
        Tensor c = integer(), n = integer(), b = integer(), bn = integer();
        FunctionBody condition = new FunctionBody(List.of(c, n), List.of(c.lessThan(n)));
        FunctionBody body = new FunctionBody(List.of(b, bn), List.of(b.add(count(1))));
        Tensor source = floating();
        Tensor loop = While.apply(List.of(source.cast(DataType.INT32)), List.of(count(3)), condition, body).getFirst();
        Tensor gradient = assertDoesNotThrow(() -> loop.cast(DataType.FLOAT64).backward().get(source));
        assertArrayEquals(new double[] {0}, TensorEvaluator.evaluate(gradient, Map.of()));
    }

    private static Tensor incrementUntil(Tensor initial, Tensor bound) {
        Tensor c = floating(), cn = floating(), b = floating(), bn = floating();
        FunctionBody condition = new FunctionBody(List.of(c, cn), List.of(c.lessThan(cn)));
        FunctionBody body = new FunctionBody(List.of(b, bn), List.of(b.add(number(1))));
        return While.apply(List.of(initial), List.of(bound), condition, body).getFirst();
    }
}
