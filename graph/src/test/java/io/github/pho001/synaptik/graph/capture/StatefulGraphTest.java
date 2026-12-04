package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.OptionalInt;

import static org.junit.jupiter.api.Assertions.*;

class StatefulGraphTest {
    @Test
    void bindingsRejectNegativeIndicesAndMissingUpdatePresence() {
        assertThrows(IllegalArgumentException.class, () -> new StateBinding(-1, OptionalInt.empty()));
        assertThrows(IllegalArgumentException.class, () -> new StateBinding(0, OptionalInt.of(-1)));
        assertThrows(NullPointerException.class, () -> new StateBinding(0, null));
    }

    @Test
    void bindingListIsAnImmutableDefensiveCopyAndSharedUpdatesAreValid() {
        Tensor a = scalar(), b = scalar();
        var schema = new StateSchema(List.of(entry("a", a), entry("b", b)));
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.forward(List.of(a)).withInputs(List.of(b, a)));
        var original = List.of(new StateBinding(1, OptionalInt.of(0)), new StateBinding(0, OptionalInt.of(0)));
        var mutable = new ArrayList<>(original);

        StatefulGraph stateful = new StatefulGraph(captured, schema, mutable, 0);
        mutable.clear();

        assertEquals(original, stateful.bindings());
        assertThrows(UnsupportedOperationException.class, () -> stateful.bindings().clear());
        assertEquals(0, stateful.forwardOutputCount());
        assertSame(captured, stateful.graph());
    }

    @Test
    void requiresExactSchemaAlignmentAndDistinctInputPorts() {
        Tensor a = scalar(), b = scalar();
        var schema = new StateSchema(List.of(entry("a", a), entry("b", b)));
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.forward(List.of(a.add(b))).withInputs(List.of(a, b)));
        StateBinding first = new StateBinding(0, OptionalInt.empty());
        StateBinding second = new StateBinding(1, OptionalInt.empty());

        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(captured, schema, List.of(first), 1));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(captured, schema,
                List.of(first, second, first), 1));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(captured, schema,
                List.of(first, first), 1));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(captured, schema,
                List.of(first, new StateBinding(2, OptionalInt.empty())), 1));
    }

    @Test
    void validatesPortDescriptorsAndUsesForwardRatherThanPhysicalUpdateIndices() {
        Tensor a = scalar();
        Tensor b = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor loss = a.mul(a);
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(List.of(loss, b), loss, List.of(a))
                .withInputs(List.of(b, a)));
        var schema = new StateSchema(List.of(entry("a", a)));

        assertEquals(3, captured.graph().outputs().size());
        assertEquals(2, captured.forwardOutputs().size());
        assertDoesNotThrow(() -> new StatefulGraph(captured, schema,
                List.of(new StateBinding(1, OptionalInt.of(0))), 1));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(captured, schema,
                List.of(new StateBinding(0, OptionalInt.empty())), 1));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(captured, schema,
                List.of(new StateBinding(1, OptionalInt.of(1))), 1));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(captured, schema,
                List.of(new StateBinding(1, OptionalInt.of(2))), 1));
    }

    @Test
    void validatesUserForwardPrefixAndAllowsGradientOnlyPublications() {
        Tensor state = scalar();
        var schema = new StateSchema(List.of(entry("a", state)));
        CapturedGraph forward = GraphCapture.capture(CaptureRequest.forward(List.of(state)).withInputs(List.of(state)));
        var bindings = List.of(new StateBinding(0, OptionalInt.empty()));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(forward, schema, bindings, -1));
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(forward, schema, bindings, 2));

        CapturedGraph gradients = GraphCapture.capture(CaptureRequest.withGradients(List.of(), state.mul(state), List.of(state))
                .withInputs(List.of(state)));
        StatefulGraph gradientOnly = new StatefulGraph(gradients, schema, bindings, 0);
        assertTrue(gradientOnly.graph().forwardOutputs().isEmpty());
        assertEquals(1, gradientOnly.graph().gradients().size());
        assertThrows(IllegalArgumentException.class, () -> new StatefulGraph(gradients, schema,
                List.of(new StateBinding(0, OptionalInt.of(0))), 0));
    }

    private static StateEntry entry(String name, Tensor tensor) {
        return new StateEntry(name, StateRole.BUFFER, tensor.descriptor());
    }

    private static Tensor scalar() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }
}
