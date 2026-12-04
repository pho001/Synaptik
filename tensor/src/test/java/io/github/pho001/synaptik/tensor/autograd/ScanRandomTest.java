package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ScanRandomTest {
    private static Tensor input(Shape shape) { return Tensor.input(DataType.FLOAT64, shape); }
    private static Tensor state() { return Tensor.input(StructuredInference.state()); }
    private static Tensor scalar(double value) { return Tensor.scalar(ScalarValue.float64(value)); }


    @Test void dropoutVjpUsesSavedPhysicalTimeMasksEvenForZeroInputs() {
        for (boolean reverse : new boolean[] {false, true}) {
            Tensor rng = state(), step = input(Shape.of(2));
            DropoutResult dropout = step.dropout(.5, GraphRngState.fromTensor(rng));
            Tensor mask = dropout.output().provenance().orElseThrow().producer().output(1);
            ScanBody body = new ScanBody(List.of(rng), List.of(step), List.of(),
                    List.of(dropout.nextState().tensor()), List.of(dropout.output()));
            Tensor actualState = state(), sequence = input(Shape.of(3, 2));
            Tensor output = Scan.apply(List.of(actualState), List.of(sequence), List.of(), body, reverse).outputs().getFirst();
            TensorProducer forward = output.provenance().orElseThrow().producer();
            // Exercise joint dispatch with explicit residual ports: the output is zero, but its
            // saved keep-mask is not. Deriving a mask from output/input or resampling is incorrect.
            List<Tensor> ports = forward.outputs().stream().map(t -> Tensor.input(t.descriptor())).toList();
            Tensor[] seeds = new Tensor[ports.size()];
            seeds[1] = Tensor.full(output.descriptor().shape(), ScalarValue.float64(1));
            var context = new VjpContext();
            List<Tensor> derivatives = VjpDispatcher.applyJoint(forward.operation(), forward.inputs(),
                    ports, Arrays.asList(seeds), context).stream()
                    .map(value -> value == null ? null : context.bind(value)).toList();
            assertNull(derivatives.getFirst());
            var values = new IdentityHashMap<Tensor, double[]>();
            values.put(actualState, new double[] {4, 8});
            values.put(sequence, new double[6]);
            for (Tensor port : ports) values.put(port, new double[Math.toIntExact(port.descriptor().shape().elementCount())]);
            Tensor savedMask = ports.get(2 + body.retainedValues().indexOf(mask));
            values.put(savedMask, new double[] {1, 0, 0, 1, 1, 1});
            assertArrayEquals(new double[] {2, 0, 0, 2, 2, 2}, TensorEvaluator.evaluate(derivatives.get(1), values));
        }
    }

    @Test void randomBranchesAndLoopsKeepExplicitStateClosedDuringAd() {
        Tensor rng = state(), step = input(Shape.of(2));
        Tensor yesState = state(), yesValue = input(Shape.of(2)), noState = state(), noValue = input(Shape.of(2));
        DropoutResult yes = yesValue.dropout(.25, GraphRngState.fromTensor(yesState));
        DropoutResult no = noValue.dropout(.5, GraphRngState.fromTensor(noState));
        List<Tensor> branch = If.apply(scalar(1).greaterThan(scalar(0)), List.of(rng, step),
                new FunctionBody(List.of(yesState, yesValue), List.of(yes.nextState().tensor(), yes.output())),
                new FunctionBody(List.of(noState, noValue), List.of(no.nextState().tensor(), no.output())));
        Tensor conditionState = state(), conditionValue = input(Shape.of(2)), conditionCount = input(Shape.scalar());
        Tensor bodyState = state(), bodyValue = input(Shape.of(2)), bodyCount = input(Shape.scalar());
        DropoutResult loopDropout = bodyValue.dropout(.25, GraphRngState.fromTensor(bodyState));
        List<Tensor> loop = While.apply(List.of(branch.get(0), branch.get(1), scalar(0)),
                new FunctionBody(List.of(conditionState, conditionValue, conditionCount), List.of(conditionCount.lessThan(scalar(2)))),
                new FunctionBody(List.of(bodyState, bodyValue, bodyCount),
                        List.of(loopDropout.nextState().tensor(), loopDropout.output(), bodyCount.add(scalar(1)))));
        ScanBody body = new ScanBody(List.of(rng), List.of(step), List.of(), List.of(loop.get(0)), List.of(loop.get(1)));
        Tensor sequence = input(Shape.of(3, 2));
        Tensor loss = Scan.apply(List.of(state()), List.of(sequence), List.of(), body, false).outputs().getFirst().sum();
        assertEquals(sequence.descriptor(), loss.backward().get(sequence).descriptor());
    }

    @Test void rejectsUndeclaredRandomStateAndNestedCaptures() {
        Tensor step = input(Shape.of(2)), hiddenState = state();
        assertThrows(IllegalArgumentException.class, () -> new ScanBody(List.of(), List.of(step), List.of(), List.of(),
                List.of(step.dropout(.5, GraphRngState.fromTensor(hiddenState)).output())));
        Tensor left = input(Shape.of(2)), right = input(Shape.of(2));
        assertThrows(IllegalArgumentException.class, () -> new FunctionBody(List.of(left),
                List.of(left.dropout(.5, GraphRngState.fromTensor(hiddenState)).output())));
        Tensor flag = Tensor.input(DataType.BOOL, Shape.scalar());
        Tensor selected = If.apply(flag, List.of(step), new FunctionBody(List.of(left), List.of(left)),
                new FunctionBody(List.of(right), List.of(right))).getFirst();
        assertThrows(IllegalArgumentException.class, () -> new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(selected)));
    }

    @Test void validatesRandomGeometryInInactiveBranchesAndWhileRegions() {
        Tensor step = input(Shape.scalar()), left = input(Shape.scalar()), right = input(Shape.scalar());
        Tensor hidden = GraphRngState.initial(1, 2).normal(Shape.ofDimensions(new DynamicDimension("hidden")), DataType.FLOAT64).output().sum();
        Tensor selected = If.apply(scalar(1).greaterThan(scalar(0)), List.of(step),
                new FunctionBody(List.of(left), List.of(left)), new FunctionBody(List.of(right), List.of(right.add(hidden)))).getFirst();
        assertThrows(IllegalArgumentException.class, () -> new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(selected)));
        Tensor condition = input(Shape.scalar()), body = input(Shape.scalar());
        Tensor loop = While.apply(List.of(step),
                new FunctionBody(List.of(condition), List.of(hidden.greaterThan(scalar(0)))),
                new FunctionBody(List.of(body), List.of(body))).getFirst();
        assertThrows(IllegalArgumentException.class, () -> new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(loop)));
    }


    @Test void lengthAwareScansStillRejectRandomAndNestedScanBodies() {
        Shape row = Shape.of(2, 3);
        Tensor step = input(row);
        ScanBody random = new ScanBody(List.of(), List.of(step), List.of(), List.of(),
                List.of(step.dropout(.5, GraphRngState.initial(3, 4)).output()));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        assertThrows(IllegalArgumentException.class, () -> Scan.apply(List.of(), List.of(input(Shape.of(4, 2, 3))), List.of(),
                lengths, 0, List.of(OptionalInt.of(0)), random, false));
        Tensor innerStep = input(Shape.of(3));
        ScanBody inner = new ScanBody(List.of(), List.of(innerStep), List.of(), List.of(), List.of(innerStep));
        Tensor nested = Scan.apply(List.of(), List.of(step), List.of(), inner, false).outputs().getFirst();
        ScanBody outer = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(nested));
        assertThrows(IllegalArgumentException.class, () -> Scan.apply(List.of(), List.of(input(Shape.of(4, 2, 3))), List.of(),
                lengths, 0, List.of(OptionalInt.of(0)), outer, false));
    }
}
