package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class StateCaptureTest {
    @Test
    void canonicalNamesBindPermutedFullInputsAndPreserveUnusedStateAndData() {
        Tensor a = scalar(), b = scalar(), data = scalar();
        Tensor unusedState = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor unusedData = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var schema = new StateSchema(List.of(entry("z/rng", StateRole.RNG, unusedState),
                entry("b", StateRole.BUFFER, b), entry("a", StateRole.PARAMETER, a)));
        Tensor update = a.sub(data);
        Tensor output = update.mul(b);
        var request = CaptureRequest.forward(List.of(output, data))
                .withInputs(List.of(unusedState, data, b, unusedData, a));

        StatefulGraph stateful = StateCapture.capture(request, schema,
                Map.of("b", b, "z/rng", unusedState, "a", a), Map.of("a", update));

        assertEquals(schema, stateful.schema());
        assertEquals(List.of(new StateBinding(4, OptionalInt.of(2)),
                new StateBinding(2, OptionalInt.empty()), new StateBinding(0, OptionalInt.empty())), stateful.bindings());
        assertEquals(2, stateful.forwardOutputCount());
        CapturedGraph captured = stateful.graph();
        var graph = captured.graph();
        assertEquals(5, graph.inputs().size());
        assertEquals(unusedState.descriptor(), graph.value(graph.inputs().get(0)).descriptor());
        assertEquals(unusedData.descriptor(), graph.value(graph.inputs().get(3)).descriptor());
        assertEquals(graph.inputs().get(1), captured.forwardOutputs().get(1));
        var inputs = Map.of(graph.inputs().get(1), new double[]{3},
                graph.inputs().get(2), new double[]{3}, graph.inputs().get(4), new double[]{7});
        assertArrayEquals(new double[]{12}, GraphEvaluator.evaluate(graph, captured.forwardOutputs().get(0), inputs));
        assertArrayEquals(new double[]{4}, GraphEvaluator.evaluate(graph, captured.forwardOutputs().get(2), inputs));
    }

    @Test
    void sharedUpdatesKeepIndependentRolesWithoutDuplicateRoots() {
        Tensor a = scalar(), b = scalar(), data = scalar();
        Tensor shared = a.add(b);
        var schema = schema(a, b);
        var request = CaptureRequest.forward(List.of(data, shared)).withInputs(List.of(b, data, a));

        StatefulGraph stateful = StateCapture.capture(request, schema,
                Map.of("a", a, "b", b), Map.of("b", shared, "a", shared));

        assertEquals(List.of(new StateBinding(2, OptionalInt.of(2)), new StateBinding(0, OptionalInt.of(3))),
                stateful.bindings());
        assertEquals(2, stateful.forwardOutputCount());
        var forward = stateful.graph().forwardOutputs();
        assertEquals(List.of(forward.get(0), forward.get(1), forward.get(1), forward.get(1)), forward);
        assertEquals(2, stateful.graph().graph().outputs().size());
        assertEquals(1, stateful.graph().graph().nodes().size());
    }

    @Test
    void sharedNewUpdateIsAppendedAsSeparateRolesInCanonicalStateOrder() {
        Tensor a = scalar(), b = scalar();
        Tensor update = a.add(b);
        StatefulGraph stateful = StateCapture.capture(CaptureRequest.forward(List.of(a)).withInputs(List.of(a, b)),
                schema(a, b), Map.of("a", a, "b", b), Map.of("b", update, "a", update));

        assertEquals(1, stateful.forwardOutputCount());
        assertEquals(3, stateful.graph().forwardOutputs().size());
        assertEquals(OptionalInt.of(1), stateful.bindings().get(0).updateIndex());
        assertEquals(OptionalInt.of(2), stateful.bindings().get(1).updateIndex());
        assertEquals(stateful.graph().forwardOutputs().get(1), stateful.graph().forwardOutputs().get(2));
        assertEquals(2, stateful.graph().graph().outputs().size());
    }

    @Test
    void equalDescriptorsAndStructurallyEqualExpressionsDoNotMergeIdentities() {
        Tensor a = scalar(), b = scalar();
        Tensor first = a.neg(), second = a.neg();
        StatefulGraph stateful = StateCapture.capture(CaptureRequest.forward(List.of(first)).withInputs(List.of(b, a)),
                schema(a, b), Map.of("a", a, "b", b), Map.of("a", second, "b", first));

        assertEquals(List.of(new StateBinding(1, OptionalInt.of(1)), new StateBinding(0, OptionalInt.of(2))),
                stateful.bindings());
        var forward = stateful.graph().forwardOutputs();
        assertEquals(3, forward.size());
        assertEquals(forward.get(0), forward.get(2));
        assertNotEquals(forward.get(0), forward.get(1));
        assertEquals(2, stateful.graph().graph().nodes().size());
    }

    @Test
    void preparedGradientUpdateAliasesForwardAndGradientPublication() {
        Tensor a = scalar(), b = scalar();
        Tensor loss = a.mul(a).add(b);
        var prepared = loss.backward();
        Tensor gradient = prepared.get(a);
        var request = CaptureRequest.fromGradients(List.of(loss, gradient), prepared, List.of(a, b))
                .withInputs(List.of(b, a));

        StatefulGraph stateful = StateCapture.capture(request, schema(a, b),
                Map.of("a", a, "b", b), Map.of("a", gradient, "b", gradient));

        CapturedGraph captured = stateful.graph();
        assertEquals(4, captured.forwardOutputs().size());
        assertEquals(captured.forwardOutputs().get(1), captured.gradients().get(0).value());
        assertEquals(captured.forwardOutputs().get(1), captured.forwardOutputs().get(2));
        assertEquals(captured.forwardOutputs().get(1), captured.forwardOutputs().get(3));
        assertEquals(OptionalInt.of(2), stateful.bindings().get(0).updateIndex());
        assertEquals(OptionalInt.of(3), stateful.bindings().get(1).updateIndex());
        assertEquals(3, captured.graph().outputs().size());
        var inputs = Map.of(captured.graph().inputs().get(0), new double[]{2},
                captured.graph().inputs().get(1), new double[]{3});
        assertArrayEquals(new double[]{6}, GraphEvaluator.evaluate(captured.graph(),
                captured.gradients().get(0).value(), inputs));
        assertArrayEquals(new double[]{1}, GraphEvaluator.evaluate(captured.graph(),
                captured.gradients().get(1).value(), inputs));
    }

    @Test
    void updateAppendedBeforeCaptureSharesPreparedGradientPhysicalResult() {
        Tensor state = scalar();
        Tensor loss = state.mul(state);
        var prepared = loss.backward();
        Tensor update = prepared.get(state);
        var request = CaptureRequest.fromGradients(List.of(loss), prepared, List.of(state)).withInputs(List.of(state));

        StatefulGraph stateful = StateCapture.capture(request, schema(state),
                Map.of("a", state), Map.of("a", update));

        assertEquals(1, stateful.forwardOutputCount());
        assertEquals(OptionalInt.of(1), stateful.bindings().getFirst().updateIndex());
        assertEquals(stateful.graph().forwardOutputs().get(1), stateful.graph().gradients().getFirst().value());
        assertEquals(2, stateful.graph().graph().outputs().size());
    }

    @Test
    void automaticGradientsAndUpdatesUseOneOrdinaryTracedCapture() {
        Tensor state = scalar();
        Tensor loss = state.mul(state);
        Tensor update = state.neg();
        var request = CaptureRequest.withGradients(List.of(loss), loss, List.of(state)).withInputs(List.of(state));
        var events = new ArrayList<TraceEvent>();

        StatefulGraph stateful = StateCapture.capture(request, schema(state), Map.of("a", state),
                Map.of("a", update), TraceContext.of(events::add));

        assertEquals(1, events.size());
        TraceEvent event = events.getFirst();
        assertEquals(TracePhase.CAPTURE, event.phase());
        assertEquals(TraceOutcome.SUCCESS, event.outcome());
        var captured = stateful.graph();
        assertEquals(new TracePayload.Graph(1, captured.graph().nodes().size(), 3), event.payload().orElseThrow());
        var inputs = Map.of(captured.graph().inputs().getFirst(), new double[]{3});
        assertArrayEquals(new double[]{9}, GraphEvaluator.evaluate(captured.graph(), captured.forwardOutputs().get(0), inputs));
        assertArrayEquals(new double[]{-3}, GraphEvaluator.evaluate(captured.graph(), captured.forwardOutputs().get(1), inputs));
        assertArrayEquals(new double[]{6}, GraphEvaluator.evaluate(captured.graph(), captured.gradients().getFirst().value(), inputs));
    }

    @Test
    void gradientOnlyRequestKeepsZeroUserForwardPrefixWithAnUpdate() {
        Tensor state = scalar();
        Tensor loss = state.mul(state);
        var request = CaptureRequest.withGradients(List.of(), loss, List.of(state)).withInputs(List.of(state));

        StatefulGraph stateful = StateCapture.capture(request, schema(state), Map.of("a", state), Map.of("a", state));

        assertEquals(0, stateful.forwardOutputCount());
        assertEquals(1, stateful.graph().forwardOutputs().size());
        assertEquals(OptionalInt.of(0), stateful.bindings().getFirst().updateIndex());
        assertEquals(1, stateful.graph().gradients().size());
    }

    @Test
    void absentUpdateIsDistinctFromExplicitIdentityUpdate() {
        Tensor state = scalar();
        var request = CaptureRequest.forward(List.of(state.neg())).withInputs(List.of(state));
        StatefulGraph absent = StateCapture.capture(request, schema(state), Map.of("a", state), Map.of());
        StatefulGraph identity = StateCapture.capture(request, schema(state), Map.of("a", state), Map.of("a", state));

        assertEquals(OptionalInt.empty(), absent.bindings().getFirst().updateIndex());
        assertEquals(1, absent.graph().forwardOutputs().size());
        assertEquals(OptionalInt.of(1), identity.bindings().getFirst().updateIndex());
        assertEquals(identity.graph().graph().inputs().getFirst(), identity.graph().forwardOutputs().get(1));
        assertEquals(1, absent.forwardOutputCount());
        assertEquals(1, identity.forwardOutputCount());
    }

    @Test
    void emptySchemaStillUsesFullExplicitDeclarationsAndOrdinaryCaptureRules() {
        Tensor data = scalar();
        var request = CaptureRequest.forward(List.of(data.neg())).withInputs(List.of(data));
        StatefulGraph stateful = StateCapture.capture(request, new StateSchema(List.of()), Map.of(), Map.of());

        assertTrue(stateful.bindings().isEmpty());
        assertEquals(GraphCapture.capture(request), stateful.graph());
        assertEquals(1, stateful.forwardOutputCount());
    }

    @Test
    void requiresFullDeclarationsAndRejectsForeignOrAliasedStateIdentities() {
        Tensor a = scalar(), b = scalar(), foreign = scalar();
        var schema = schema(a, b);
        var declared = CaptureRequest.forward(List.of(a)).withInputs(List.of(a, b));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(CaptureRequest.forward(List.of(a)),
                schema, Map.of("a", a, "b", b), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(declared,
                schema, Map.of("a", a, "b", foreign), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(declared,
                schema, Map.of("a", a, "b", a), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(declared,
                schema, Map.of("a", a, "b", b.neg()), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(
                CaptureRequest.forward(List.of(a.add(foreign))).withInputs(List.of(a, b)),
                schema, Map.of("a", a, "b", b), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(declared,
                schema, Map.of("a", a, "b", b), Map.of("a", foreign.neg())));
    }

    @Test
    void rejectsMissingExtraUnknownAndMistypedMappings() {
        Tensor state = scalar();
        var schema = schema(state);
        var request = CaptureRequest.forward(List.of(state)).withInputs(List.of(state));
        Tensor wrongType = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor wrongShape = Tensor.input(DataType.FLOAT64, Shape.of(1));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema, Map.of(), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema,
                Map.of("a", state, "extra", scalar()), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema,
                Map.of("other", state), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema,
                Map.of("a", state), Map.of("other", state)));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema,
                Map.of("a", wrongType), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema,
                Map.of("a", wrongShape), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema,
                Map.of("a", state), Map.of("a", wrongType)));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.capture(request, schema,
                Map.of("a", state), Map.of("a", wrongShape)));
    }

    @Test
    void projectsOnlySelectedRootValuesWithoutPublishingAnnotationRoots() {
        Tensor state = scalar(), data = scalar(), unused = scalar(), foreign = scalar();
        Tensor output = data.mul(data);
        Tensor intermediate = state.neg();
        Tensor disconnected = state.neg();
        Tensor update = intermediate.add(data);
        var request = CaptureRequest.forward(List.of(output)).withInputs(List.of(data, unused, state));

        var mapped = StateCapture.captureForwardWithValues(request, schema(state), Map.of("a", state),
                Map.of("a", update), Set.of(unused, intermediate, update, disconnected, foreign.neg()));

        var graph = mapped.graph().graph().graph();
        assertEquals(List.of(new ValueId(3), new ValueId(5)), graph.outputs());
        assertEquals(1, mapped.graph().forwardOutputCount());
        assertEquals(List.of(new StateBinding(2, OptionalInt.of(1))), mapped.graph().bindings());
        assertEquals(3, graph.nodes().size());
        assertEquals(3, mapped.values().size());
        assertEquals(new ValueId(1), mapped.values().get(unused));
        assertEquals(new ValueId(4), mapped.values().get(intermediate));
        assertEquals(new ValueId(5), mapped.values().get(update));
        assertFalse(mapped.values().containsKey(output));
        assertFalse(mapped.values().containsKey(disconnected));
        assertThrows(UnsupportedOperationException.class, () -> mapped.values().put(output, new ValueId(3)));
        assertThrows(UnsupportedOperationException.class,
                () -> mapped.values().entrySet().iterator().next().setValue(new ValueId(0)));
    }

    @Test
    void projectsInputAndSharedUpdateAliasesToTheirExistingBoundaryValues() {
        Tensor a = scalar(), b = scalar();
        Tensor shared = a.add(b);
        var request = CaptureRequest.forward(List.of(b, shared)).withInputs(List.of(b, a));
        var schema = schema(a, b);
        var inputs = Map.of("a", a, "b", b);
        var updates = Map.of("a", shared, "b", shared);

        var mapped = StateCapture.captureForwardWithValues(request, schema, inputs, updates, Set.of(b, shared));

        assertEquals(StateCapture.capture(request, schema, inputs, updates), mapped.graph());
        assertEquals(List.of(new StateBinding(1, OptionalInt.of(2)), new StateBinding(0, OptionalInt.of(3))),
                mapped.graph().bindings());
        assertEquals(List.of(new ValueId(0), new ValueId(2), new ValueId(2), new ValueId(2)),
                mapped.graph().graph().forwardOutputs());
        assertEquals(2, mapped.values().size());
        assertEquals(new ValueId(0), mapped.values().get(b));
        assertEquals(new ValueId(2), mapped.values().get(shared));
    }

    @Test
    void projectsCanonicalMultiOutputSlotsOfReusedStructuredBodiesOnlyAtRoot() {
        Tensor state = scalar(), formal = scalar();
        Tensor predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        Tensor local = formal.neg();
        FunctionBody branch = FunctionBody.recomputing(List.of(formal), List.of(local, local));
        List<Tensor> first = If.apply(predicate, List.of(state), branch, branch);
        List<Tensor> second = If.apply(predicate, List.of(state), branch, branch);
        Tensor usedTwice = first.get(1).mul(first.get(1));
        var request = CaptureRequest.forward(List.of(usedTwice, second.getFirst()))
                .withInputs(List.of(predicate, state));
        var schema = schema(state);
        var inputs = Map.of("a", state);
        var updates = Map.of("a", first.getFirst());

        var mapped = StateCapture.captureForwardWithValues(request, schema, inputs, updates,
                Set.of(first.getFirst(), first.get(1), second.get(1), formal, local));
        var graph = mapped.graph().graph().graph();

        assertEquals(StateCapture.capture(request, schema, inputs, updates), mapped.graph());
        assertEquals(List.of(new ValueId(4), new ValueId(5), new ValueId(2)), graph.outputs());
        assertEquals(List.of(new ValueId(3), new ValueId(3)), graph.nodes().get(1).inputs());
        var operation = assertInstanceOf(GraphOperation.If.class, graph.nodes().getFirst().operation());
        assertEquals(List.of(new ValueId(1), new ValueId(1)), operation.whenTrue().results());
        assertEquals(3, mapped.values().size());
        assertEquals(new ValueId(2), mapped.values().get(first.getFirst()));
        assertEquals(new ValueId(3), mapped.values().get(first.get(1)));
        assertEquals(new ValueId(6), mapped.values().get(second.get(1)));
        assertFalse(mapped.values().containsKey(formal));
        assertFalse(mapped.values().containsKey(local));
        assertThrows(IllegalArgumentException.class, () -> StateCapture.captureForwardWithValues(
                request.withInputs(List.of(predicate, state, formal)), schema, inputs, updates, Set.of()));
    }

    @Test
    void rejectsGradientRequestsEvenWithForwardPublications() {
        Tensor state = scalar();
        Tensor loss = state.mul(state);
        var request = CaptureRequest.withGradients(loss, List.of(state)).withInputs(List.of(state));

        var failure = assertThrows(IllegalArgumentException.class, () -> StateCapture.captureForwardWithValues(
                request, schema(state), Map.of("a", state), Map.of(), Set.of(loss)));
        assertTrue(failure.getMessage().contains("forward-only"));
    }

    private static StateSchema schema(Tensor state) {
        return new StateSchema(List.of(entry("a", StateRole.PARAMETER, state)));
    }

    private static StateSchema schema(Tensor a, Tensor b) {
        return new StateSchema(List.of(entry("b", StateRole.BUFFER, b), entry("a", StateRole.PARAMETER, a)));
    }

    private static StateEntry entry(String name, StateRole role, Tensor tensor) {
        return new StateEntry(name, role, tensor.descriptor());
    }

    private static Tensor scalar() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }
}
