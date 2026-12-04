package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class IfAutogradTest {
    private static Tensor input() { return Tensor.input(DataType.FLOAT64, Shape.scalar()); }
    private static Tensor predicate() { return Tensor.input(DataType.BOOL, Shape.scalar()); }
    private static double value(Tensor output, Map<Tensor, double[]> bindings) {
        return TensorEvaluator.evaluate(output, bindings)[0];
    }
    private static void assertValue(double expected, Tensor output, Map<Tensor, double[]> bindings) {
        assertEquals(expected, value(output, bindings), 1e-10);
    }

    @Test void doesNotEvaluateInvalidInactiveBranchOrItsUnboundOperand() {
        Tensor a = input(), unusedA = input(), unusedB = input(), b = input();
        FunctionBody whenTrue = new FunctionBody(List.of(a, unusedA), List.of(a.mul(a)));
        FunctionBody whenFalse = new FunctionBody(List.of(unusedB, b), List.of(b.log()));
        Tensor p = predicate(), x = input(), unbound = input();
        Tensor output = If.apply(p, List.of(x, unbound), whenTrue, whenFalse).getFirst();
        Map<Tensor, double[]> bindings = Map.of(p, new double[] {1}, x, new double[] {3});
        assertValue(9, output, bindings);
        assertValue(6, output.backward().get(x), bindings);
        assertValue(0, output.backward().get(unbound), bindings);
        TensorProducer producer = output.provenance().orElseThrow().producer();
        int falseResidual = 1 + whenTrue.retainedValues().size();
        assertValue(0, producer.output(falseResidual), Map.of(p, new double[] {1}));
        assertValue(9, output, Map.of(p, new double[] {1}, x, new double[] {3}, unbound, new double[] {-1}));
        assertValue(2, output, Map.of(p, new double[] {0}, unbound, new double[] {Math.exp(2)}));
    }

    @Test void differentiatesSelectedBranchesThroughThirdOrder() {
        Tensor a = input(), b = input();
        FunctionBody whenTrue = new FunctionBody(List.of(a), List.of(a.mul(a).mul(a)));
        FunctionBody whenFalse = new FunctionBody(List.of(b), List.of(b.exp()));
        Tensor p = predicate(), x = input();
        Tensor output = If.apply(p, List.of(x), whenTrue, whenFalse).getFirst();
        Tensor first = output.backward().get(x), second = first.backward().get(x), third = second.backward().get(x);
        Map<Tensor, double[]> yes = Map.of(p, new double[] {1}, x, new double[] {2});
        assertValue(12, first, yes);
        assertValue(12, second, yes);
        assertValue(6, third, yes);
        Map<Tensor, double[]> no = Map.of(p, new double[] {0}, x, new double[] {2});
        assertValue(Math.exp(2), first, no);
        assertValue(Math.exp(2), second, no);
        assertValue(Math.exp(2), third, no);
    }

    @Test void accumulatesTiedActualsByFormalPositionAndMultipleOutputs() {
        Tensor a = input(), b = input(), c = input(), d = input();
        FunctionBody whenTrue = new FunctionBody(List.of(a, b), List.of(a.mul(b), a.add(b)));
        FunctionBody whenFalse = new FunctionBody(List.of(c, d), List.of(c.add(d), c.mul(d)));
        Tensor p = predicate(), tied = input();
        List<Tensor> outputs = If.apply(p, List.of(tied, tied), whenTrue, whenFalse);
        Tensor loss = outputs.getFirst().add(outputs.get(1));
        Tensor gradient = loss.backward().get(tied);
        for (double selected : new double[] {0, 1}) {
            Map<Tensor, double[]> bindings = Map.of(p, new double[] {selected}, tied, new double[] {3});
            assertValue(15, loss, bindings);
            assertValue(8, gradient, bindings);
            assertValue(2, gradient.backward().get(tied), bindings);
        }
    }

    @Test void schedulesAllUnevenDepthPortConsumersBeforeTheirProducer() {
        Tensor a = input(), b = input(), p = predicate(), x = input();
        List<Tensor> ports = If.apply(p, List.of(x),
                new FunctionBody(List.of(a), List.of(a.mul(a), a.add(a))),
                new FunctionBody(List.of(b), List.of(b.mul(b), b.add(b))));
        Tensor shallow = ports.getFirst(), deep = ports.get(1);
        Tensor loss = shallow.add(deep.mul(deep).mul(deep));
        var derivatives = loss.backward();
        assertSame(loss, derivatives.output());
        assertTrue(derivatives.asMap().containsKey(shallow));
        assertTrue(derivatives.asMap().containsKey(deep));
        for (double selected : new double[] {0, 1}) {
            Map<Tensor, double[]> bindings = Map.of(p, new double[] {selected}, x, new double[] {3});
            assertValue(222, derivatives.get(x), bindings);
            assertValue(1, derivatives.get(shallow), bindings);
            assertValue(108, derivatives.get(deep), bindings);
            assertValue(146, derivatives.get(x).backward().get(x), bindings);
        }
    }

    @Test void combinesUnevenDepthMultiportConsumersInClosedReverseWithTiedActuals() {
        Tensor a = input(), b = input(), c = input(), d = input();
        FunctionBody whenTrue = new FunctionBody(List.of(a, b), List.of(a.mul(b), a.add(b)));
        FunctionBody whenFalse = new FunctionBody(List.of(c, d), List.of(c.mul(d), c.add(d)));
        Tensor branchInput = input(), falseInput = input();
        List<Tensor> ports = If.apply(Tensor.scalar(ScalarValue.bool(true)),
                List.of(branchInput, branchInput), whenTrue, whenFalse);
        Tensor shallow = ports.getFirst(), deep = ports.get(1);
        Tensor branchLoss = shallow.add(deep.mul(deep).mul(deep));
        Tensor p = predicate(), x = input();
        Tensor loss = If.apply(p, List.of(x),
                new FunctionBody(List.of(branchInput), List.of(branchLoss)),
                new FunctionBody(List.of(falseInput), List.of(falseInput.neg()))).getFirst();
        var derivatives = loss.backward();
        Tensor first = derivatives.get(x), second = first.backward().get(x);
        Map<Tensor, double[]> active = Map.of(p, new double[] {1}, x, new double[] {3});
        assertValue(225, loss, active);
        assertValue(222, first, active);
        assertValue(146, second, active);
        Map<Tensor, double[]> inactive = Map.of(p, new double[] {0}, x, new double[] {3});
        assertValue(-3, loss, inactive);
        assertValue(-1, first, inactive);
        assertValue(0, second, inactive);
    }

    @Test void differentiatesNonlinearBranchesTwice() {
        Tensor a = input(), b = input(), p = predicate(), x = input();
        FunctionBody whenTrue = new FunctionBody(List.of(a), List.of(a.exp()));
        FunctionBody whenFalse = new FunctionBody(List.of(b), List.of(b.sqrt()));
        Tensor output = If.apply(p, List.of(x), whenTrue, whenFalse).getFirst();
        Map<Tensor, double[]> bindings = Map.of(p, new double[] {0}, x, new double[] {4});
        Tensor first = output.backward().get(x);
        assertValue(.25, first, bindings);
        assertValue(-.03125, first.backward().get(x), bindings);
        Map<Tensor, double[]> activeExp = Map.of(p, new double[] {1}, x, new double[] {4});
        assertValue(Math.exp(4), first, activeExp);
        assertValue(Math.exp(4), first.backward().get(x), activeExp);
    }

    @Test void differentiatesPrivateResidualPortsWithActiveOrZeroSemantics() {
        Tensor a = input(), b = input(), p = predicate(), x = input();
        FunctionBody whenTrue = new FunctionBody(List.of(a), List.of(a.exp()));
        FunctionBody whenFalse = new FunctionBody(List.of(b), List.of(b.mul(b)));
        TensorProducer forward = If.apply(p, List.of(x), whenTrue, whenFalse).getFirst().provenance().orElseThrow().producer();
        Tensor trueResidual = forward.output(1), falseResidual = forward.output(2);
        Map<Tensor, double[]> yes = Map.of(p, new double[] {1}, x, new double[] {2});
        Map<Tensor, double[]> no = Map.of(p, new double[] {0}, x, new double[] {2});
        Tensor trueFirst = trueResidual.backward().get(x), falseFirst = falseResidual.backward().get(x);
        assertValue(Math.exp(2), trueFirst, yes);
        assertValue(Math.exp(2), trueFirst.backward().get(x), yes);
        assertValue(0, trueFirst, no);
        assertValue(4, falseFirst, no);
        assertValue(2, falseFirst.backward().get(x), no);
        assertValue(0, falseFirst, yes);
    }

    @Test void returnsNullForDisconnectedAndNonFloatingInputs() {
        Tensor a = input(), unusedA = input(), integerA = Tensor.input(DataType.INT64, Shape.scalar());
        Tensor b = input(), unusedB = input(), integerB = Tensor.input(DataType.INT64, Shape.scalar());
        Tensor booleanA = predicate(), booleanB = predicate();
        FunctionBody whenTrue = new FunctionBody(List.of(a, unusedA, integerA, booleanA),
                List.of(a.add(integerA.cast(DataType.FLOAT64)).add(booleanA.cast(DataType.FLOAT64))));
        FunctionBody whenFalse = new FunctionBody(List.of(b, unusedB, integerB, booleanB), List.of(b));
        Tensor p = predicate(), x = input(), unused = input(), integer = Tensor.input(DataType.INT64, Shape.scalar()), bool = predicate();
        Tensor output = If.apply(p, List.of(x, unused, integer, bool), whenTrue, whenFalse).getFirst();
        TensorProducer forward = output.provenance().orElseThrow().producer();
        List<Tensor> contributions = VjpDispatcher.apply(forward.operation(),
                forward.inputs(), forward.outputs(), 0, Tensor.scalar(ScalarValue.float64(1)));
        assertNull(contributions.getFirst());
        assertNotNull(contributions.get(1));
        assertNull(contributions.get(2));
        assertNull(contributions.get(3));
        assertNull(contributions.get(4));
        assertFalse(output.backward().asMap().containsKey(unused));
    }

    @Test void differentiatesNestedConditionalsWithoutLeakingSourceLocals() {
        Tensor innerTrue = input(), innerFalse = input(), outerTrue = input(), outerFalse = input();
        Tensor nested = If.apply(Tensor.scalar(ScalarValue.bool(false)), List.of(outerTrue),
                new FunctionBody(List.of(innerTrue), List.of(innerTrue.exp())),
                new FunctionBody(List.of(innerFalse), List.of(innerFalse.mul(innerFalse)))).getFirst();
        Tensor p = predicate(), x = input();
        Tensor output = If.apply(p, List.of(x), new FunctionBody(List.of(outerTrue), List.of(nested)),
                new FunctionBody(List.of(outerFalse), List.of(outerFalse.neg()))).getFirst();
        Map<Tensor, double[]> bindings = Map.of(p, new double[] {1}, x, new double[] {3});
        Tensor first = output.backward().get(x);
        assertValue(6, first, bindings);
        assertValue(2, first.backward().get(x), bindings);
    }

    @Test void differentiatesZeroIterationWhileInsideLazyConditional() {
        Tensor conditionFormal = input(), bodyFormal = input(), branchFormal = input(), otherFormal = input();
        FunctionBody condition = new FunctionBody(List.of(conditionFormal), List.of(Tensor.scalar(ScalarValue.bool(false))));
        FunctionBody body = new FunctionBody(List.of(bodyFormal), List.of(bodyFormal.log()));
        Tensor loop = While.apply(List.of(branchFormal), condition, body).getFirst();
        Tensor p = predicate(), x = input();
        Tensor output = If.apply(p, List.of(x), new FunctionBody(List.of(branchFormal), List.of(loop)),
                new FunctionBody(List.of(otherFormal), List.of(otherFormal.neg()))).getFirst();
        Tensor first = output.backward().get(x);
        Tensor second = first.backward().get(x);
        for (int selected : List.of(0, 1)) {
            Map<Tensor, double[]> bindings = Map.of(p, new double[] {selected}, x, new double[] {0});
            assertValue(selected == 1 ? 1 : -1, first, bindings);
            assertValue(0, second, bindings);
        }
    }
}
