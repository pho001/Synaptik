package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.BiFunction;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ModelPreparationTest {
    private static final TensorDescriptor INPUT = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1));
    private static final TensorDescriptor TRAIN_TARGET = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1));
    private static final TensorDescriptor EVAL_TARGET = new TensorDescriptor(DataType.INT32, Shape.scalar());
    private static final Sgd OPTIMIZER = new Sgd(.25);

    @Test void preparesDetachedValuesWithSeparatePhaseSignaturesAndOrderedMetrics() {
        var model = model();
        var supplied = StateSnapshot.of(model.schema(), rawValues());
        var standalone = ModelPreparation.inference(model, supplied);
        assertTrue(standalone.program().training().isEmpty());
        assertTrue(standalone.program().evaluation().isEmpty());
        assertEquals(List.of(INPUT), inputs(standalone.program().inference()));
        assertModelBits(supplied, standalone.state());

        var trainMetrics = new LinkedHashMap<String, BiFunction<Tensor, Tensor, MetricValue>>();
        trainMetrics.put("wide", ModelPreparationTest::wideError);
        trainMetrics.put("narrow", ModelPreparationTest::squaredError);
        var evalMetrics = new LinkedHashMap<String, BiFunction<Tensor, Tensor, MetricValue>>();
        evalMetrics.put("narrow", ModelPreparationTest::squaredError);
        evalMetrics.put("wide", (prediction, target) -> new MetricValue(
                prediction.cast(DataType.FLOAT64).sub(target.cast(DataType.FLOAT64)),
                Tensor.scalar(ScalarValue.int64(1))));
        var objective = new ModelPreparation.Objective(0, TRAIN_TARGET, (prediction, target) -> {
            assertEquals(INPUT, prediction.descriptor());
            return squaredError(prediction, target).total();
        }, trainMetrics);
        var evaluation = new ModelPreparation.Evaluation(1, EVAL_TARGET, evalMetrics);
        trainMetrics.clear();
        evalMetrics.clear();

        var schedule = LearningRateSchedule.constant();
        var artifact = Autocast.to(DataType.BFLOAT16).call(() -> ModelPreparation.training(model, supplied, objective,
                Optional.of(evaluation), OPTIMIZER, true, Optional.of(schedule)));
        var step = artifact.program().training().orElseThrow();
        var validation = artifact.program().evaluation().orElseThrow();
        assertEquals(standalone.program().inference(), artifact.program().inference());
        assertEquals(List.of(INPUT, TRAIN_TARGET), inputs(step.graph()).subList(0, 2));
        assertEquals(List.of(INPUT, EVAL_TARGET), inputs(validation.graph()));
        assertEquals(List.of("wide", "narrow"), step.metrics());
        assertEquals(List.of(DataType.FLOAT32, DataType.FLOAT64, DataType.INT64, DataType.FLOAT32, DataType.INT64),
                outputTypes(step.graph()).subList(0, 5));
        assertEquals(List.of("narrow", "wide"), validation.metrics());
        assertEquals(List.of(DataType.FLOAT32, DataType.INT64, DataType.FLOAT64, DataType.INT64),
                outputTypes(validation.graph()));
        assertEquals(List.of("weight"), step.parameters());
        assertTrue(updates(step.graph(), "weight"));
        assertTrue(updates(step.graph(), "running"));
        assertFalse(updates(step.graph(), "frozen"));
        assertFalse(updates(validation.graph(), "running"));
        assertFalse(updates(artifact.program().inference(), "running"));
        assertEquals(Optional.of(schedule), step.learningRate());
        assertTrue(step.accumulationClear().isPresent());
        assertEquals(new LearningRateState(0, .25, 1), LearningRateState.from(artifact.state(), OPTIMIZER));
        assertModelBits(supplied, artifact.state());
    }

    @Test void rejectsValuesWithDifferentRolesEvenWhenNamesAndDtypesMatch() {
        var model = model();
        var wrongSchema = new StateSchema(List.of(model.schema().entry("frozen"), model.schema().entry("running"),
                new StateEntry("weight", StateRole.BUFFER, INPUT)));
        var wrongValues = StateSnapshot.of(wrongSchema, rawValues());
        assertThrows(IllegalArgumentException.class, () -> ModelPreparation.inference(model, wrongValues));
        assertThrows(IllegalArgumentException.class, () -> ModelPreparation.training(model, wrongValues,
                objective(0), Optional.empty(), OPTIMIZER, false, Optional.empty()));
    }

    @Test void rejectsInvalidOutputSelectionsIndependently() {
        var model = model();
        var values = StateSnapshot.of(model.schema(), rawValues());
        assertThrows(IllegalArgumentException.class, () -> ModelPreparation.training(model, values, objective(-1),
                Optional.empty(), OPTIMIZER, false, Optional.empty()));
        var evaluation = new ModelPreparation.Evaluation(2, EVAL_TARGET, Map.of("error", ModelPreparationTest::wideError));
        assertThrows(IllegalArgumentException.class, () -> ModelPreparation.training(model, values, objective(0),
                Optional.of(evaluation), OPTIMIZER, false, Optional.empty()));
    }

    @Test void rejectsVectorObjectivesAndEmptyTrainingSelections() {
        var model = model();
        var values = StateSnapshot.of(model.schema(), rawValues());
        var vector = new ModelPreparation.Objective(0, TRAIN_TARGET, (prediction, target) -> prediction, Map.of());
        assertThrows(IllegalArgumentException.class, () -> ModelPreparation.training(model, values, vector,
                Optional.empty(), OPTIMIZER, false, Optional.empty()));
        var frozen = model.withTrainableParameters(List.of());
        assertThrows(IllegalArgumentException.class, () -> ModelPreparation.training(frozen, values, objective(0),
                Optional.empty(), OPTIMIZER, false, Optional.empty()));
    }

    @Test void rejectsEmptyEvaluationAndBlankPublicationNames() {
        assertThrows(IllegalArgumentException.class, () -> new ModelPreparation.Evaluation(0, EVAL_TARGET, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new ModelPreparation.Objective(0, TRAIN_TARGET,
                (prediction, target) -> prediction.sum(), Map.of(" ", ModelPreparationTest::wideError)));
    }

    private static ModelPreparation.Objective objective(int output) {
        return new ModelPreparation.Objective(output, TRAIN_TARGET,
                (prediction, target) -> squaredError(prediction, target).total(), Map.of());
    }

    private static Map<String, byte[]> rawValues() {
        return Map.of("weight", f32(3.25f), "frozen", f32(-0.0f), "running", f32(2));
    }

    private static Model model() {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, INPUT),
                new StateEntry("frozen", StateRole.PARAMETER, scalar), new StateEntry("running", StateRole.BUFFER, scalar)));
        var leaves = Map.of("weight", Tensor.input(INPUT), "frozen", Tensor.input(scalar), "running", Tensor.input(scalar));
        return Model.define(PrecisionPolicy.FLOAT32, List.of(INPUT), schema, leaves, (data, state, mode) -> {
            Tensor product = data.getFirst().mul(state.get("weight")).add(state.get("frozen"));
            if (mode == ForwardMode.TRAINING) {
                return new ForwardResult(List.of(product.neg(), product.sum()),
                        Map.of("running", state.get("running").add(ScalarValue.float32(1))));
            }
            return ForwardResult.of(List.of(product, product.sum()));
        }).withTrainableParameters(List.of("weight"));
    }

    private static MetricValue squaredError(Tensor prediction, Tensor target) {
        Tensor error = prediction.sub(target.cast(DataType.FLOAT32)).reshape(INPUT.shape());
        return new MetricValue(error.matmul(error).reshape(Shape.scalar()), Tensor.scalar(ScalarValue.int64(1)));
    }

    private static MetricValue wideError(Tensor prediction, Tensor target) {
        return MetricValue.mean(prediction.cast(DataType.FLOAT64).sub(target.cast(DataType.FLOAT64)));
    }

    private static List<TensorDescriptor> inputs(StatefulGraph capture) {
        var graph = capture.graph().graph();
        var bound = capture.bindings().stream().map(binding -> binding.inputIndex()).toList();
        var result = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < graph.inputs().size(); i++) {
            if (!bound.contains(i)) result.add(graph.value(graph.inputs().get(i)).descriptor());
        }
        return result;
    }

    private static List<DataType> outputTypes(StatefulGraph capture) {
        return capture.graph().forwardOutputs().subList(0, capture.forwardOutputCount()).stream()
                .map(id -> capture.graph().graph().value(id).descriptor().dataType()).toList();
    }

    private static boolean updates(StatefulGraph graph, String name) {
        return graph.bindings().get(graph.schema().indexOf(name)).updateIndex().isPresent();
    }

    private static void assertModelBits(StateSnapshot expected, StateSnapshot actual) {
        for (var entry : expected.schema().entries()) {
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
        }
    }

    private static byte[] f32(float value) {
        return ByteBuffer.allocate(Float.BYTES).order(ByteOrder.nativeOrder()).putFloat(value).array();
    }
}
