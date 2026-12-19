package io.github.pho001.synaptik.iree;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class IreeWorkflowTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
    private static final String WEIGHT = "model/weight";
    @TempDir Path directory;

    @Test
    void sgdAndAdamWArtifactsResumeNumericalTrajectoriesInNewRuntimes() throws Exception {
        for (Optimizer optimizer : List.of(new Sgd(.125, .5, .1), new AdamW(.125, .5, .75, .25, .1))) {
            String counter = optimizer instanceof Sgd ? "optimizer/sgd/step" : "optimizer/adamw/step";
            Path trainingFile = directory.resolve(optimizer.getClass().getSimpleName() + ".synmodel");
            Path inferenceFile = directory.resolve(optimizer.getClass().getSimpleName() + "-inference.synmodel");
            var inputs = List.of(value(.5f), value(0));
            var losses = new ArrayList<Float>();
            var states = new ArrayList<StateSnapshot>();
            double weight = 2, momentum = 0, first = 0, second = 0;
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"));
                 var session = Execution.on(runtime).training(regression())
                         .objective(SCALAR, (prediction, target) -> {
                             Tensor error = prediction.sub(target);
                             return error.mul(error);
                         }).optimizer(optimizer).compile()) {
                for (int step = 1; step <= 4; step++) {
                    double expectedLoss = weight * weight * .25;
                    double gradient = weight * .5;
                    if (optimizer instanceof Sgd) {
                        double direction = gradient + weight * .1;
                        momentum = step == 1 ? direction : momentum * .5 + direction;
                        weight -= .125 * momentum;
                    } else {
                        first = .5 * first + .5 * gradient;
                        second = .75 * second + .25 * gradient * gradient;
                        double direction = (first / (1 - Math.pow(.5, step)))
                                / (Math.sqrt(second / (1 - Math.pow(.75, step))) + .25);
                        weight = weight * (1 - .125 * .1) - .125 * direction;
                    }
                    float loss = session.run(inputs).toFloatArray()[0];
                    assertEquals(expectedLoss, loss, 2e-6, "loss at step " + step);
                    assertEquals(weight, stateValue(session.modelSnapshot(), WEIGHT).toFloatArray()[0], 2e-6,
                            "weight at step " + step);
                    assertEquals(step, stateValue(session.snapshot(), counter).toLongArray()[0]);
                    if (step == 2) {
                        session.save(trainingFile);
                        session.saveInference(inferenceFile);
                    }
                    losses.add(loss);
                    states.add(session.snapshot());
                }
            }
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"));
                 var resumed = Execution.on(runtime).load(trainingFile).compileTraining();
                 var inference = Execution.on(runtime).load(inferenceFile).compileInference()) {
                assertSnapshot(states.get(1), resumed.snapshot());
                float savedWeight = stateValue(states.get(1), WEIGHT).toFloatArray()[0];
                assertEquals(savedWeight * .5f, inference.run(List.of(value(.5f))).getFirst().toFloatArray()[0], 2e-6);
                for (int step = 2; step < 4; step++) {
                    assertEquals(losses.get(step), resumed.run(inputs).toFloatArray()[0], 2e-6);
                    assertSnapshot(states.get(step), resumed.snapshot());
                    assertEquals(step + 1, stateValue(resumed.snapshot(), counter).toLongArray()[0]);
                }
                resumed.restore(states.get(1));
                assertEquals(losses.get(2), resumed.run(inputs).toFloatArray()[0], 2e-6);
                assertSnapshot(states.get(2), resumed.snapshot());
            }
        }
    }

    @Test
    void conditionalKeepsInvalidInactiveBranchOutOfOutputsAndGradients() {
        Model positive = pure(List.of(SCALAR), (values, state, mode) ->
                ForwardResult.of(values.getFirst().mul(values.getFirst())));
        Model negative = pure(List.of(SCALAR), (values, state, mode) ->
                ForwardResult.of(values.getFirst().neg().log()));
        Model conditional = ControlFlow.conditional("sign", values -> values.getFirst().greaterThan(number(0)),
                positive, negative);
        Tensor x = Tensor.input(SCALAR);
        Tensor output = conditional.forward(x, ForwardMode.TRAINING).output();
        Tensor gradient = output.backward().get(x);
        try (var runtime = IreeBackend.open()) {
            var execution = Execution.on(runtime);
            assertValues(execution.compute(List.of(output, gradient), Map.of(x, value(3))),
                    new float[][]{{9}, {6}});
            assertValues(execution.compute(List.of(output, gradient), Map.of(x, value(-2))),
                    new float[][]{{(float) Math.log(2)}, {-.5f}});
        }
    }

    @Test
    void whileDifferentiatesDynamicCarryIncludingZeroTrips() {
        Model body = pure(List.of(SCALAR, SCALAR), (values, state, mode) ->
                ForwardResult.of(values.getFirst().mul(number(2))));
        Model loop = ControlFlow.whileLoop("double", 1,
                values -> values.getFirst().lessThan(values.get(1)), body);
        Tensor x = Tensor.input(SCALAR), limit = Tensor.input(SCALAR);
        Tensor output = loop.forward(List.of(x, limit), ForwardMode.TRAINING).output();
        Tensor gradient = output.backward().get(x);
        try (var runtime = IreeBackend.open()) {
            var execution = Execution.on(runtime);
            assertValues(execution.compute(List.of(output, gradient), Map.of(x, value(1), limit, value(8))),
                    new float[][]{{8}, {8}});
            assertValues(execution.compute(List.of(output, gradient), Map.of(x, value(1), limit, value(0))),
                    new float[][]{{1}, {1}});
        }
    }

    @Test
    void scanPreservesCarryEmissionsAndGradientsIncludingEmptySequence() {
        Model step = pure(List.of(SCALAR, SCALAR, SCALAR), (values, state, mode) -> {
            Tensor next = values.get(0).add(values.get(1).mul(values.get(2)));
            return new ForwardResult(List.of(next, next), Map.of());
        });
        try (var runtime = IreeBackend.open()) {
            var execution = Execution.on(runtime);
            for (int length : new int[]{3, 0}) {
                Tensor carry = Tensor.input(SCALAR), weight = Tensor.input(SCALAR);
                Tensor sequence = Tensor.input(DataType.FLOAT32, Shape.of(length));
                Model scan = ControlFlow.scan("sum", step, 1, List.of(sequence.descriptor()), 0, false);
                ForwardResult result = scan.forward(List.of(carry, sequence, weight), ForwardMode.TRAINING);
                Tensor loss = result.outputs().get(0).add(result.outputs().get(1).sum());
                var gradients = loss.backward();
                var roots = List.of(result.outputs().get(0), result.outputs().get(1),
                        gradients.get(weight), gradients.get(carry), gradients.get(sequence));
                float[] elements = length == 0 ? new float[]{} : new float[]{2, 3, 4};
                var values = execution.compute(roots, Map.of(carry, value(1), weight, value(.5f),
                        sequence, HostValue.floats(Shape.of(length), elements)));
                assertValues(values, length == 0
                        ? new float[][]{{1}, {}, {0}, {1}, {}}
                        : new float[][]{{5.5f}, {2, 3.5f, 5.5f}, {25}, {4}, {2, 1.5f, 1}});
            }
        }
    }

    private static Model regression() {
        Tensor weight = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry(WEIGHT, StateRole.PARAMETER, SCALAR)));
        return Model.define(PrecisionPolicy.FLOAT32, List.of(SCALAR), schema, Map.of(WEIGHT, weight),
                StateSnapshot.of(schema, Map.of(WEIGHT, value(2).toByteArray())),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get(WEIGHT))));
    }

    private static Model pure(List<TensorDescriptor> inputs, Model.Definition definition) {
        return Model.define(PrecisionPolicy.FLOAT32, inputs, new StateSchema(List.of()), Map.of(), definition);
    }

    private static HostValue stateValue(StateSnapshot snapshot, String name) {
        return HostValue.copyOf(snapshot.schema().entry(name).descriptor(), snapshot.data(name));
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (StateEntry entry : expected.schema().entries()) {
            HostValue left = stateValue(expected, entry.name()), right = stateValue(actual, entry.name());
            if (entry.descriptor().dataType() == DataType.FLOAT32)
                assertArrayEquals(left.toFloatArray(), right.toFloatArray(), 2e-6f, entry.name());
            else assertArrayEquals(left.toByteArray(), right.toByteArray(), entry.name());
        }
    }

    private static void assertValues(List<HostValue> actual, float[][] expected) {
        assertEquals(expected.length, actual.size());
        for (int i = 0; i < expected.length; i++)
            assertArrayEquals(expected[i], actual.get(i).toFloatArray(), 2e-6f, "output " + i);
    }

    private static Tensor number(float value) { return Tensor.scalar(ScalarValue.float32(value)); }
    private static HostValue value(float value) { return HostValue.floats(Shape.scalar(), value); }
}
