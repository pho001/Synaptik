package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class ModelExecutionTest {
    private static final List<PrecisionPolicy> MIXED_POLICIES =
            List.of(PrecisionPolicy.MIXED_FLOAT16, PrecisionPolicy.MIXED_BFLOAT16);
    private static final Sgd SGD = new Sgd(.125, .5, .125);
    // These are valid F32 coefficients; epsilon underflows in F16 and beta2 rounds to one in BF16.
    private static final AdamW ADAM = new AdamW(.125, .9, .999, 1e-8, .125);

    @TempDir Path directory;

    @Test
    void mixedDenseInferenceUsesDetachedSeededStateAndOwnsItsAmbientPrecision() {
        for (var policy : MIXED_POLICIES) {
            var model = Model.builder().input(DataType.FLOAT32, 2, 2).seed(2026)
                    .linear(2).relu().linear(1).precision(policy).build();
            StateSnapshot initial = model.initialState();
            Tensor input = Tensor.input(model.inputDescriptor().dataType(), model.inputDescriptor().shape());
            DataType opposite = policy.computeType() == DataType.FLOAT16 ? DataType.BFLOAT16 : DataType.FLOAT16;
            Tensor output = Autocast.to(opposite).call(() -> model.forward(input));
            var declarations = new ArrayList<Tensor>();
            declarations.add(input);
            for (var entry : model.schema().entries()) declarations.add(model.stateInputs().get(entry.name()));
            var captured = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(declarations),
                    model.schema(), model.stateInputs(), Map.of());
            float[] values = {1, 2, -2, .5f};
            float[] firstWeight = stateWithShape(initial, Shape.of(2, 2));
            float[] firstBias = stateWithShape(initial, Shape.of(2));
            float[] secondWeight = stateWithShape(initial, Shape.of(1, 2));
            float[] secondBias = stateWithShape(initial, Shape.of(1));
            float[] hidden = affine(values, 2, 2, firstWeight, firstBias, policy.computeType());
            for (int i = 0; i < hidden.length; i++) hidden[i] = Math.max(0, hidden[i]);
            float[] expected = affine(hidden, 2, 2, secondWeight, secondBias, policy.computeType());
            try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(captured));
                 var state = runtime.uploadState(initial);
                 var data = runtime.upload(input.descriptor(), floats(values));
                 var result = function.execute(state, List.of(data))) {
                assertEquals(model.outputDescriptor(), result.outputs().getFirst().descriptor());
                assertEquals(policy.computeType(), result.outputs().getFirst().descriptor().dataType());
                assertArrayEquals(expected, unpack(result.outputs().getFirst()),
                        policy.computeType() == DataType.BFLOAT16 ? .015625f : .001953125f, policy.name());
                assertSnapshot(initial, state.snapshot());
            }
            assertSnapshot(initial, model.initialState());
        }
    }

    @Test
    void mixedConvolutionAndFlattenExecuteNchwGeometryWithSeededWeights() {
        for (var policy : MIXED_POLICIES) {
            var model = Model.builder().input(DataType.FLOAT32, 1, 1, 3, 3).precision(policy)
                    .seed(31).conv2d(1, 2, 2).flatten().build();
            StateSnapshot initial = model.initialState();
            Tensor input = Tensor.input(model.inputDescriptor().dataType(), model.inputDescriptor().shape());
            Tensor output = model.forward(input);
            var declarations = new ArrayList<Tensor>();
            declarations.add(input);
            for (var entry : model.schema().entries()) declarations.add(model.stateInputs().get(entry.name()));
            var captured = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(declarations),
                    model.schema(), model.stateInputs(), Map.of());
            float[] values = {1, 2, 4, 2, 4, 8, 4, 8, 16};
            float[] weight = stateWithShape(initial, Shape.of(1, 1, 2, 2));
            float bias = stateWithShape(initial, Shape.of(1))[0];
            float[] expected = new float[4];
            for (int row = 0; row < 2; row++) {
                for (int column = 0; column < 2; column++) {
                    float sum = 0;
                    for (int y = 0; y < 2; y++) {
                        for (int x = 0; x < 2; x++) {
                            sum += values[(row + y) * 3 + column + x] * low(weight[y * 2 + x], policy.computeType());
                        }
                    }
                    expected[row * 2 + column] = low(low(sum, policy.computeType()) + low(bias, policy.computeType()),
                            policy.computeType());
                }
            }
            try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(captured));
                 var state = runtime.uploadState(initial);
                 var data = runtime.upload(input.descriptor(), floats(values));
                 var result = function.execute(state, List.of(data))) {
                assertEquals(Shape.of(1, 4), result.outputs().getFirst().descriptor().shape());
                assertEquals(policy.computeType(), result.outputs().getFirst().descriptor().dataType());
                float[] actual = unpack(result.outputs().getFirst());
                for (int i = 0; i < expected.length; i++) {
                    float relativeTolerance = policy.computeType() == DataType.BFLOAT16 ? .008f : .001f;
                    assertEquals(expected[i], actual[i], Math.max(1e-6f, Math.abs(expected[i]) * relativeTolerance),
                            policy + " element " + i);
                }
            }
        }
    }

    @Test
    void mixedSgdAndAdamWTrainFromSeparateInitialStateAndResumeExactlyOnRebuiltGraphs() throws Exception {
        for (var policy : MIXED_POLICIES) {
            for (boolean adam : new boolean[]{false, true}) {
                Problem problem = regression(policy, adam);
                StateSnapshot modelValues = problem.model().initialState();
                StateSnapshot initial = problem.step().initialState(modelValues);
                for (var entry : modelValues.schema().entries()) {
                    assertEquals(DataType.FLOAT32, entry.descriptor().dataType());
                    assertArrayEquals(bytes(modelValues, entry.name()), bytes(initial, entry.name()));
                }
                Run baseline;
                try (var runtime = XlaBackend.open();
                     var function = runtime.compile(StableHloLowering.lower(problem.step().graph()));
                     var input = runtime.upload(problem.input().descriptor(), floats(1));
                     var target = runtime.upload(problem.target().descriptor(), floats(0))) {
                    baseline = train(runtime, function, initial, List.of(input, target), 6, 2, problem, true);
                }
                assertSnapshot(modelValues, problem.model().initialState());
                String optimizer = adam ? "adamw" : "sgd";
                assertEquals(6, ByteBuffer.wrap(bytes(baseline.finalState(), "optimizer/" + optimizer + "/step"))
                        .order(ByteOrder.nativeOrder()).getLong());
                Path checkpoint = directory.resolve(policy.name() + "-" + optimizer + ".state");
                Checkpoint.save(checkpoint, baseline.checkpoint());
                Problem rebuilt = regression(policy, adam);
                assertSnapshot(modelValues, rebuilt.model().initialState());
                try (var runtime = XlaBackend.open();
                     var function = runtime.compile(StableHloLowering.lower(rebuilt.step().graph()));
                     var input = runtime.upload(rebuilt.input().descriptor(), floats(1));
                     var target = runtime.upload(rebuilt.target().descriptor(), floats(0))) {
                    Run resumed = train(runtime, function, Checkpoint.load(checkpoint, rebuilt.step().schema()),
                            List.of(input, target), 4, 0, rebuilt, false);
                    assertSnapshot(baseline.finalState(), resumed.finalState());
                    assertArrayEquals(baseline.loss(), resumed.loss());
                }
            }
        }
    }

    @Test
    void mixedLengthAwareRnnReturnsTheLastValidStateAndPreservesZeroLengthRows() {
        for (var policy : MIXED_POLICIES) {
            var model = Model.builder().input(DataType.FLOAT32, 3, 2, 1).precision(policy)
                    .rnn(new RecurrentOptions(1, SequenceLengths.SHARED_INPUT)).finalHidden().build();
            StateSnapshot initial = model.initialState(Map.of(
                    "layers/0/inputWeight", floats(.5f),
                    "layers/0/hiddenWeight", floats(.25f),
                    "layers/0/bias", floats(.125f)));
            Tensor values = Tensor.input(model.inputDescriptors().get(0));
            Tensor lengths = Tensor.input(model.inputDescriptors().get(1));
            Tensor output = model.forward(List.of(values, lengths)).getFirst();
            var declarations = new ArrayList<Tensor>(List.of(values, lengths));
            for (var entry : model.schema().entries()) declarations.add(model.stateInputs().get(entry.name()));
            var captured = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(declarations),
                    model.schema(), model.stateInputs(), Map.of());
            float first = low((float) Math.tanh(1.125), policy.computeType());
            float expected = low((float) Math.tanh(-.375 + .25 * first), policy.computeType());
            try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(captured));
                 var state = runtime.uploadState(initial);
                 var data = runtime.upload(values.descriptor(), floats(2, 4, -1, 8, .5f, 16));
                 var counts = runtime.upload(lengths.descriptor(), ByteBuffer.allocate(16)
                         .order(ByteOrder.nativeOrder()).putLong(2).putLong(0).array());
                 var result = function.execute(state, List.of(data, counts))) {
                assertEquals(Shape.of(2, 1), result.outputs().getFirst().descriptor().shape());
                float[] actual = unpack(result.outputs().getFirst());
                assertEquals(expected, actual[0], policy.computeType() == DataType.FLOAT16 ? .001 : .01);
                assertEquals(0, actual[1], 0);
            }
        }
    }

    private static Problem regression(PrecisionPolicy policy, boolean adam) {
        var model = Model.builder().input(DataType.FLOAT32, 1, 1).precision(policy)
                .seed(17).linear(1, false).build();
        Tensor input = Tensor.input(model.inputDescriptor().dataType(), model.inputDescriptor().shape());
        Tensor target = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        Tensor loss = Autocast.to(policy.computeType()).call(() ->
                model.forward(input).meanSquaredError(target, LossReduction.MEAN));
        assertEquals(DataType.FLOAT32, loss.descriptor().dataType());
        var request = new TrainingRequest(loss, List.of(input, target), model.schema(), model.stateInputs(), model.parameters());
        TrainingStep step = Autocast.to(policy.computeType()).call(() ->
                adam ? TrainingStep.adamW(request, ADAM) : TrainingStep.sgd(request, SGD));
        return new Problem(model, step, input, target, policy, adam);
    }

    private static Run train(DeviceRuntime runtime, StatefulFunction function, StateSnapshot initial,
                             List<DeviceBuffer> data, int iterations, int checkpointAt, Problem problem, boolean checkFirst) {
        DeviceState current = runtime.uploadState(initial);
        StateSnapshot checkpoint = null;
        byte[] lastLoss = null;
        try {
            for (int i = 0; i < iterations; i++) {
                try (var result = function.execute(current, data)) {
                    assertEquals(DataType.FLOAT32, result.outputs().getFirst().descriptor().dataType());
                    if (i == iterations - 1) lastLoss = result.outputs().getFirst().toHost();
                    if (checkFirst && i == 0) {
                        String parameter = problem.model().parameters().getFirst();
                        float weight = numbers(bytes(initial, parameter))[0];
                        float prediction = low(weight, problem.policy().computeType());
                        assertArrayEquals(new float[]{prediction * prediction}, unpack(result.outputs().getFirst()), 2e-6f);
                        assertFirstUpdate(problem, weight, 2 * prediction, result.nextState().snapshot());
                    }
                    DeviceState next = result.takeState();
                    current.close();
                    current = next;
                }
                if (i + 1 == checkpointAt) checkpoint = current.snapshot();
            }
            return new Run(checkpoint, current.snapshot(), lastLoss);
        } finally {
            current.close();
        }
    }

    private static void assertFirstUpdate(Problem problem, float weight, float gradient, StateSnapshot actual) {
        String parameter = problem.model().parameters().getFirst();
        double expected;
        if (problem.adam()) {
            double first = (1 - (float) ADAM.beta1()) * gradient;
            double second = (1 - (float) ADAM.beta2()) * gradient * gradient;
            assertEquals(first, numbers(bytes(actual, "optimizer/adamw/first/" + parameter))[0], 2e-7);
            assertEquals(second, numbers(bytes(actual, "optimizer/adamw/second/" + parameter))[0], 2e-7);
            // At step one, bias correction cancels both moment coefficients.
            expected = weight * (1 - ADAM.learningRate() * ADAM.weightDecay())
                    - ADAM.learningRate() * gradient / (Math.abs(gradient) + (float) ADAM.epsilon());
        } else {
            double direction = gradient + SGD.weightDecay() * weight;
            assertEquals(direction, numbers(bytes(actual, "optimizer/sgd/momentum/" + parameter))[0], 2e-7);
            expected = weight - SGD.learningRate() * direction;
        }
        assertEquals(DataType.FLOAT32, actual.schema().entry(parameter).descriptor().dataType());
        assertEquals(expected, numbers(bytes(actual, parameter))[0], 2e-6, problem.policy().name());
    }

    private static float[] affine(float[] input, int rows, int features, float[] weight, float[] bias, DataType type) {
        int outputs = bias.length;
        float[] result = new float[rows * outputs];
        for (int row = 0; row < rows; row++) {
            for (int out = 0; out < outputs; out++) {
                float sum = 0;
                for (int in = 0; in < features; in++) {
                    sum += low(input[row * features + in], type) * low(weight[out * features + in], type);
                }
                result[row * outputs + out] = low(low(sum, type) + low(bias[out], type), type);
            }
        }
        return result;
    }

    private static float[] stateWithShape(StateSnapshot state, Shape shape) {
        var entries = state.schema().entries().stream().filter(entry -> entry.descriptor().shape().equals(shape)).toList();
        assertEquals(1, entries.size(), "This reference needs an unambiguous state shape " + shape);
        return numbers(bytes(state, entries.getFirst().name()));
    }

    private static float low(float value, DataType type) {
        return type == DataType.FLOAT16 ? Float.float16ToFloat(Float.floatToFloat16(value))
                : BFloat16Bits.toFloat(BFloat16Bits.fromFloat(value));
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }

    private static float[] numbers(byte[] values) {
        var bytes = ByteBuffer.wrap(values).order(ByteOrder.nativeOrder());
        var result = new float[values.length / Float.BYTES];
        for (int i = 0; i < result.length; i++) result[i] = bytes.getFloat();
        return result;
    }

    private static float[] unpack(DeviceBuffer buffer) {
        if (buffer.descriptor().dataType() == DataType.FLOAT32) return numbers(buffer.toHost());
        var bytes = ByteBuffer.wrap(buffer.toHost()).order(ByteOrder.nativeOrder());
        var result = new float[bytes.remaining() / Short.BYTES];
        for (int i = 0; i < result.length; i++) result[i] = buffer.descriptor().dataType() == DataType.FLOAT16
                ? Float.float16ToFloat(bytes.getShort()) : BFloat16Bits.toFloat(bytes.getShort());
        return result;
    }

    private static byte[] bytes(StateSnapshot state, String name) { return state.data(name).toArray(JAVA_BYTE); }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
    }

    private record Problem(Model model, TrainingStep step, Tensor input, Tensor target, PrecisionPolicy policy, boolean adam) {}
    private record Run(StateSnapshot checkpoint, StateSnapshot finalState, byte[] loss) {}
}
