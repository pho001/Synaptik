package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class TrainingRequestTest {
    @Test
    void lossMustBeFloatingAndScalar() {
        Tensor parameter = scalar();
        for (Tensor loss : List.of(Tensor.input(DataType.FLOAT32, Shape.of(1)),
                Tensor.scalar(ScalarValue.int64(1)), Tensor.scalar(ScalarValue.bool(true)))) {
            assertThrows(IllegalArgumentException.class, () -> request(loss, parameter));
        }
    }

    @Test
    void stateInputsMustExactlyMatchSchemaAndDescriptors() {
        Tensor parameter = scalar();
        StateSchema schema = schema("p", StateRole.PARAMETER, parameter);
        for (Map<String, Tensor> inputs : List.of(Map.<String, Tensor>of(), Map.of("other", parameter),
                Map.of("p", parameter, "extra", scalar()),
                Map.of("p", Tensor.input(DataType.FLOAT32, Shape.scalar())))) {
            assertThrows(IllegalArgumentException.class,
                    () -> new TrainingRequest(parameter, List.of(), schema, inputs, List.of("p")));
        }
    }

    @Test
    void dataAndStateMustBeDistinctInputLeaves() {
        Tensor parameter = scalar(), data = scalar();
        StateSchema schema = schema("p", StateRole.PARAMETER, parameter);
        for (List<Tensor> dataInputs : List.of(List.of(parameter), List.of(data, data), List.of(data.mul(data)))) {
            assertThrows(IllegalArgumentException.class,
                    () -> new TrainingRequest(parameter, dataInputs, schema, Map.of("p", parameter), List.of("p")));
        }
        Tensor nonleaf = parameter.mul(parameter);
        assertThrows(IllegalArgumentException.class, () -> request(nonleaf, nonleaf));
        StateSchema aliases = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, parameter.descriptor()),
                new StateEntry("alias", StateRole.BUFFER, parameter.descriptor())));
        assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(parameter, List.of(), aliases,
                Map.of("p", parameter, "alias", parameter), List.of("p")));
    }

    @Test
    void parameterSelectionMustBeNonemptyUniqueKnownFloatingParameterState() {
        Tensor parameter = scalar();
        StateSchema schema = schema("p", StateRole.PARAMETER, parameter);
        for (List<String> selection : List.of(List.<String>of(), List.of("p", "p"), List.of("unknown"))) {
            assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(parameter, List.of(), schema,
                    Map.of("p", parameter), selection));
        }
        for (StateRole role : List.of(StateRole.BUFFER, StateRole.RNG)) {
            assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(parameter, List.of(),
                    schema("p", role, parameter), Map.of("p", parameter), List.of("p")));
        }
        Tensor integer = Tensor.input(DataType.INT64, Shape.scalar());
        assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(parameter, List.of(parameter),
                schema("p", StateRole.PARAMETER, integer), Map.of("p", integer), List.of("p")));
    }

    @Test
    void rejectsEntireReservedTrainingNamespacesButNotSimilarModelNames() {
        Tensor parameter = scalar();
        for (String name : List.of("optimizer/sgd", "optimizer/sgd/step", "optimizer/sgd/master/p",
                "optimizer/adamw", "optimizer/adamw/step", "optimizer/adamw/first/p",
                "optimizer/adamw/second/p", "optimizer/adamw/master/p", "training/loss_scale",
                "training/loss_scale/scale", "training/loss_scale/finite_steps", "training/loss_scale/model/p",
                "optimizer/adam", "optimizer/adam/step", "optimizer/groups", "optimizer/groups/0/sgd/momentum/p",
                "training/accumulation", "training/accumulation/pending", "training/accumulation/gradients/p")) {
            assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(parameter, List.of(),
                    schema(name, StateRole.PARAMETER, parameter), Map.of(name, parameter), List.of(name)));
        }
        for (String name : List.of("optimizer/sgd-other", "optimizer/adamw-other", "optimizer/adam-other",
                "optimizer/groups-other", "training/accumulation-other", "model/optimizer/adamw",
                "training/loss_scale-other", "model/training/loss_scale")) {
            assertDoesNotThrow(() -> new TrainingRequest(parameter, List.of(),
                    schema(name, StateRole.PARAMETER, parameter), Map.of(name, parameter), List.of(name)));
        }
    }

    @Test
    void explicitUpdatesCannotOverwriteSelectionOrInventOrMistypeState() {
        Tensor parameter = scalar(), buffer = scalar();
        StateSchema schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, parameter.descriptor()),
                new StateEntry("buffer", StateRole.BUFFER, buffer.descriptor())));
        Map<String, Tensor> inputs = Map.of("p", parameter, "buffer", buffer);
        for (Map<String, Tensor> updates : List.of(Map.of("p", parameter), Map.of("unknown", buffer),
                Map.of("buffer", Tensor.scalar(ScalarValue.int64(1))))) {
            assertThrows(IllegalArgumentException.class, () -> new TrainingRequest(parameter, List.of(), schema,
                    inputs, List.of("p"), updates, Optional.empty(), Map.of(), Optional.empty(), List.of(), false));
        }
    }

    @Test
    void defensivelySnapshotsAllCallerCollectionsAndExposesImmutableViews() {
        Tensor parameter = scalar(), input = scalar(), target = scalar(), buffer = scalar();
        StateSchema schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, parameter.descriptor()),
                new StateEntry("buffer", StateRole.BUFFER, buffer.descriptor())));
        var dataInputs = new ArrayList<>(List.of(input, target));
        var stateInputs = new HashMap<>(Map.of("p", parameter, "buffer", buffer));
        var parameters = new ArrayList<>(List.of("p"));
        Tensor update = buffer.add(input);
        var updates = new HashMap<>(Map.of("buffer", update));
        var metrics = new LinkedHashMap<String, MetricValue>();
        metrics.put("prediction", MetricValue.mean(parameter.mul(input)));
        metrics.put("desired", MetricValue.mean(target));
        TrainingRequest request = new TrainingRequest(parameter.mul(input).sub(target), dataInputs, schema, stateInputs,
                parameters, updates, Optional.empty(), metrics, Optional.empty(), List.of(), false);
        dataInputs.clear();
        stateInputs.clear();
        parameters.clear();
        updates.clear();
        metrics.clear();
        assertSame(input, request.dataInputs().get(0));
        assertSame(target, request.dataInputs().get(1));
        assertSame(parameter, request.stateInputs().get("p"));
        assertSame(buffer, request.stateInputs().get("buffer"));
        assertSame(update, request.updates().get("buffer"));
        assertEquals(List.of("prediction", "desired"), TrainingStep.capture(request, new Sgd(0.5)).metrics());
        assertThrows(UnsupportedOperationException.class, () -> request.dataInputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> request.stateInputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> request.parameters().clear());
        assertThrows(UnsupportedOperationException.class, () -> request.updates().clear());
        assertThrows(UnsupportedOperationException.class, () -> request.metrics().clear());
    }

    @Test
    void lossScalingIsExplicitImmutableAndPreservesRequestBindings() {
        Tensor parameter = scalar(), buffer = scalar();
        StateSchema schema = new StateSchema(List.of(
                new StateEntry("p", StateRole.PARAMETER, parameter.descriptor()),
                new StateEntry("buffer", StateRole.BUFFER, buffer.descriptor())));
        Tensor update = buffer.add(parameter);
        TrainingRequest original = new TrainingRequest(parameter, List.of(), schema,
                Map.of("p", parameter, "buffer", buffer), List.of("p"), Map.of("buffer", update), Optional.empty(),
                Map.of(), Optional.empty(), List.of(), false);
        assertEquals(Optional.empty(), original.lossScaling());
        assertEquals(Optional.empty(), request(parameter, parameter).lossScaling());
        LossScaling policy = new LossScaling(8, 3, 2, 0.5f, 1, 32);
        TrainingRequest scaled = original.withLossScaling(policy);
        assertEquals(Optional.of(policy), scaled.lossScaling());
        assertEquals(Optional.empty(), original.lossScaling());
        assertSame(original.loss(), scaled.loss());
        assertEquals(original.dataInputs(), scaled.dataInputs());
        assertSame(schema, scaled.schema());
        assertEquals(original.stateInputs(), scaled.stateInputs());
        assertEquals(original.parameters(), scaled.parameters());
        assertEquals(original.updates(), scaled.updates());
        assertSame(update, scaled.updates().get("buffer"));
        assertEquals(Optional.of(LossScaling.dynamic()),
                scaled.withLossScaling(LossScaling.dynamic()).lossScaling());
        assertThrows(NullPointerException.class, () -> original.withLossScaling(null));
        assertThrows(NullPointerException.class, () -> new TrainingRequest(parameter, List.of(), schema,
                original.stateInputs(), original.parameters(), original.updates(), null,
                Map.of(), Optional.empty(), List.of(), false));
        assertEquals(scaled, new TrainingRequest(parameter, List.of(), schema, original.stateInputs(),
                original.parameters(), original.updates(), Optional.of(policy),
                Map.of(), Optional.empty(), List.of(), false));
    }

    @Test
    void captureRejectsUndeclaredLossOrUpdateLeavesRatherThanGuessingTheirIdentity() {
        Tensor parameter = scalar(), foreign = scalar(), buffer = scalar();
        TrainingRequest wrongLossIdentity = request(parameter.mul(foreign), parameter);
        assertThrows(IllegalArgumentException.class, () -> TrainingStep.capture(wrongLossIdentity, new Sgd(0.5)));
        StateSchema schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, parameter.descriptor()),
                new StateEntry("buffer", StateRole.BUFFER, buffer.descriptor())));
        TrainingRequest wrongUpdateIdentity = new TrainingRequest(parameter, List.of(), schema,
                Map.of("p", parameter, "buffer", buffer), List.of("p"), Map.of("buffer", foreign),
                Optional.empty(), Map.of(), Optional.empty(), List.of(), false);
        assertThrows(IllegalArgumentException.class, () -> TrainingStep.capture(wrongUpdateIdentity, new Sgd(0.5)));
    }

    @Test
    void tiedParameterUsesOneExplicitStateNameAndDisconnectedSelectionIsSupported() {
        Tensor parameter = scalar();
        assertDoesNotThrow(() -> TrainingStep.capture(request(parameter.mul(parameter).add(parameter), parameter), new Sgd(0.5)));
        assertDoesNotThrow(() -> TrainingStep.capture(request(Tensor.scalar(ScalarValue.float64(1)), parameter), new Sgd(0.5)));
    }

    private static TrainingRequest request(Tensor loss, Tensor parameter) {
        return new TrainingRequest(loss, List.of(), schema("p", StateRole.PARAMETER, parameter),
                Map.of("p", parameter), List.of("p"));
    }

    private static StateSchema schema(String name, StateRole role, Tensor value) {
        return new StateSchema(List.of(new StateEntry(name, role, value.descriptor())));
    }

    private static Tensor scalar() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }
}
