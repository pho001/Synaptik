package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class EmbeddingNormalizationSessionTest {
    private static final double TOLERANCE = 2e-5;
    private static final String[] PARAMETERS = {
            "layers/0/weight", "layers/1/scale", "layers/1/bias", "layers/2/scale"
    };
    private static final long[][] BATCHES = {{1, 1, 3}, {0, 3, 0}, {3, 1, 3}, {2, 2, 1}};
    private static final double[][] TARGETS = {
            {.25, -.5, .75, .5, -.25, 1},
            {-.5, .25, 1, -.75, .5, .25},
            {.75, -.25, -.5, .5, 1, -.5},
            {-.25, .75, .5, -.5, -.75, .25}
    };
    @TempDir Path directory;

    @Test
    void repeatedIntegerTokensAccumulateSgdUpdatesAndInferenceReadsTheCurrentTable() {
        for (var type : List.of(DataType.INT32, DataType.INT64)) {
            Model model = Model.builder().input(type, 3).embedding(4, 2).build();
            double[] table = {.5, -.5, 1, 2, -1, .25, 2, -1};
            StateSnapshot initial = model.initialState(Map.of("layers/0/weight", floats(table)));
            try (var runtime = XlaBackend.open();
                 var session = squaredError(Execution.on(runtime), model).optimizer(new Sgd(.125))
                         .initialState(initial).compile()) {
                for (int step = 0; step < 3; step++) {
                    long[] ids = BATCHES[step];
                    double[] gradient = new double[table.length];
                    double loss = 0;
                    for (int token = 0; token < ids.length; token++) {
                        for (int column = 0; column < 2; column++) {
                            int offset = (int) ids[token] * 2 + column;
                            double error = table[offset] - TARGETS[step][token * 2 + column];
                            loss += error * error;
                            gradient[offset] += 2 * error;
                        }
                    }
                    assertEquals(loss, run(session, model, ids, TARGETS[step]).toFloatArray()[0], TOLERANCE);
                    for (int i = 0; i < table.length; i++) table[i] -= .125 * gradient[i];
                    StateSnapshot current = session.snapshot();
                    assertValues(current, "layers/0/weight", table);
                    assertCounter(current, "optimizer/sgd/step", step + 1);
                    long[] probe = {3, 2, 1};
                    assertInference(runtime, session, model, probe, lookup(table, probe));
                }
            }
        }
    }

    @Test
    void mixedIntegerNormalizationChainResumesAdamAndScalerExactlyAndCheckedIndicesPublishNothing() throws Exception {
        // Pair the two integer bindings with the two mixed policies; standalone dtype coverage lives in XLA tests.
        for (var policy : List.of(PrecisionPolicy.MIXED_FLOAT16, PrecisionPolicy.MIXED_BFLOAT16)) {
            DataType type = policy == PrecisionPolicy.MIXED_FLOAT16 ? DataType.INT32 : DataType.INT64;
            Model model = chain(type, policy);
            var oracle = new ChainOracle();
            StateSnapshot saved;
            StateSnapshot expected;
            byte[][] continuationLoss = new byte[2][];
            Path file = directory.resolve(policy.name() + ".synstate");
            try (var runtime = XlaBackend.open();
                 var session = adam(Execution.on(runtime), model).initialState(oracle.initial(model)).compile()) {
                assertAdamStep(runtime, session, model, oracle, 0);
                StateSnapshot beforeOverflow = session.snapshot();
                HostValue overflow = run(session, model, BATCHES[0], new double[]{
                        Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY,
                        Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY});
                assertEquals(Float.POSITIVE_INFINITY, overflow.toFloatArray()[0]);
                oracle.skip();
                StateSnapshot afterOverflow = session.snapshot();
                oracle.assertState(afterOverflow);
                for (var entry : beforeOverflow.schema().entries()) {
                    if (!entry.name().startsWith("training/loss_scale/")) {
                        assertArrayEquals(bytes(beforeOverflow, entry.name()), bytes(afterOverflow, entry.name()), entry.name());
                    }
                }
                assertInference(runtime, session, model, BATCHES[0], oracle.predict(BATCHES[0]));
                assertAdamStep(runtime, session, model, oracle, 1);
                saved = session.snapshot();
                Checkpoint.save(file, saved);
                StateSnapshot loaded = Checkpoint.load(file, saved.schema());
                assertSnapshot(saved, loaded);
                saved = loaded;
                assertCheckedRejections(runtime, session, model);
                for (int i = 2; i < 4; i++) {
                    continuationLoss[i - 2] = assertAdamStep(runtime, session, model, oracle, i);
                }
                expected = session.snapshot();
            }
            // Reconstruct both the model graph and runtime: no executable or device state is reused.
            Model rebuilt = chain(type, policy);
            try (var runtime = XlaBackend.open();
                 var resumed = adam(Execution.on(runtime), rebuilt).resume(saved).compile()) {
                assertSnapshot(saved, resumed.snapshot());
                for (int i = 2; i < 4; i++) {
                    assertArrayEquals(continuationLoss[i - 2], run(resumed, rebuilt, BATCHES[i], TARGETS[i]).toByteArray());
                }
                assertSnapshot(expected, resumed.snapshot());
                assertInference(runtime, resumed, rebuilt, BATCHES[3], oracle.predict(BATCHES[3]));
            }
        }
    }

    private static Model chain(DataType type, PrecisionPolicy policy) {
        return Model.builder().input(type, 3).precision(policy).embedding(4, 2)
                .layerNorm(Shape.of(2), 1).rmsNorm(Shape.of(2), 1).build();
    }

    private static TrainingBuilder squaredError(Execution execution, Model model) {
        return execution.training(model).objective(model.outputDescriptor(), (prediction, target) -> {
            Tensor error = prediction.sub(target);
            return error.mul(error).sum();
        });
    }

    private static TrainingBuilder adam(Execution execution, Model model) {
        return squaredError(execution, model).optimizer(new AdamW(.05, .5, .75, .2, .1))
                .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64));
    }

    private static HostValue run(TrainingSession session, Model model, long[] ids, double[] targets) {
        return session.run(List.of(HostValue.copyOf(model.inputDescriptor(), indices(model.inputDescriptor().dataType(), ids)),
                HostValue.copyOf(model.outputDescriptor(), floats(targets))));
    }

    private static byte[] assertAdamStep(DeviceRuntime runtime, TrainingSession session, Model model,
                                         ChainOracle oracle, int batch) {
        double loss = oracle.step(BATCHES[batch], TARGETS[batch]);
        HostValue actual = run(session, model, BATCHES[batch], TARGETS[batch]);
        assertEquals(loss, actual.toFloatArray()[0], TOLERANCE);
        oracle.assertState(session.snapshot());
        assertInference(runtime, session, model, BATCHES[batch], oracle.predict(BATCHES[batch]));
        return actual.toByteArray();
    }

    private static void assertCheckedRejections(DeviceRuntime runtime, TrainingSession session, Model model) {
        DataType type = model.inputDescriptor().dataType();
        long huge = type == DataType.INT32 ? Integer.MAX_VALUE : Long.MAX_VALUE;
        StateSnapshot before = session.snapshot();
        byte[] targetBytes = floats(TARGETS[2]);
        byte[] goodBytes = indices(type, BATCHES[2]);
        try (var target = runtime.upload(model.outputDescriptor(), targetBytes);
             var good = runtime.upload(model.inputDescriptor(), goodBytes)) {
            for (long bad : new long[]{-1, 4, huge}) {
                byte[] invalidBytes = indices(type, 1, bad, 1);
                try (var invalid = runtime.upload(model.inputDescriptor(), invalidBytes)) {
                    assertThrows(IllegalArgumentException.class, () -> {
                        try (var ignored = session.step(List.of(invalid, target))) { }
                    }, "training index " + bad);
                    assertSnapshot(before, session.snapshot());
                    assertThrows(IllegalArgumentException.class, () -> {
                        try (var ignored = session.infer(List.of(invalid))) { }
                    }, "inference index " + bad);
                    assertSnapshot(before, session.snapshot());
                    assertArrayEquals(invalidBytes, invalid.toHost());
                    assertArrayEquals(targetBytes, target.toHost());
                }
            }
            try (var inference = session.infer(List.of(good))) {
                assertArrayEquals(new ChainOracle(before).predict(BATCHES[2]),
                        read(inference.outputs().getFirst().toHost()), TOLERANCE);
            }
            assertArrayEquals(goodBytes, good.toHost());
            assertSnapshot(before, session.snapshot());
        }
    }

    private static void assertInference(DeviceRuntime runtime, TrainingSession session, Model model,
                                        long[] ids, double[] expected) {
        StateSnapshot before = session.snapshot();
        try (var input = runtime.upload(model.inputDescriptor(), indices(model.inputDescriptor().dataType(), ids));
             var result = session.infer(List.of(input))) {
            assertArrayEquals(expected, read(result.outputs().getFirst().toHost()), TOLERANCE);
        }
        assertSnapshot(before, session.snapshot());
    }

    /** Independent host calculus for embedding -> affine LayerNorm(epsilon=1) -> affine RMSNorm(epsilon=1). */
    private static final class ChainOracle {
        final double[][] parameter = {{.5, -.5, 1, 2, -1, .25, 2, -1}, {1.25, .75}, {.125, -.25}, {.75, 1.5}};
        final double[][] first = {new double[8], new double[2], new double[2], new double[2]};
        final double[][] second = {new double[8], new double[2], new double[2], new double[2]};
        int step, finiteSteps;
        double scale = 8;

        ChainOracle() { }

        ChainOracle(StateSnapshot current) {
            for (int i = 0; i < PARAMETERS.length; i++) parameter[i] = read(bytes(current, PARAMETERS[i]));
        }

        StateSnapshot initial(Model model) {
            Map<String, byte[]> values = new LinkedHashMap<>();
            for (int i = 0; i < PARAMETERS.length; i++) values.put(PARAMETERS[i], floats(parameter[i]));
            return model.initialState(values);
        }

        double[] predict(long[] ids) {
            double[] output = new double[ids.length * 2];
            for (int token = 0; token < ids.length; token++) {
                double[] x = lookup(parameter[0], new long[]{ids[token]});
                double center = (x[0] + x[1]) / 2;
                double inverse = 1 / Math.sqrt((x[0] - center) * (x[0] - center) + 1);
                double a = (x[0] - center) * inverse * parameter[1][0] + parameter[2][0];
                double b = (x[1] - center) * inverse * parameter[1][1] + parameter[2][1];
                double rmsInverse = 1 / Math.sqrt((a * a + b * b) / 2 + 1);
                output[token * 2] = a * rmsInverse * parameter[3][0];
                output[token * 2 + 1] = b * rmsInverse * parameter[3][1];
            }
            return output;
        }

        double step(long[] ids, double[] target) {
            double[][] gradient = {new double[8], new double[2], new double[2], new double[2]};
            double[] prediction = predict(ids);
            double loss = 0;
            for (int token = 0; token < ids.length; token++) {
                int row = (int) ids[token] * 2;
                double center = (parameter[0][row] + parameter[0][row + 1]) / 2;
                double delta = parameter[0][row] - center;
                double inverse = 1 / Math.sqrt(delta * delta + 1);
                double[] z = {delta * inverse, -delta * inverse};
                double[] affine = new double[2];
                double[] upstream = new double[2];
                for (int c = 0; c < 2; c++) {
                    affine[c] = z[c] * parameter[1][c] + parameter[2][c];
                    double error = prediction[token * 2 + c] - target[token * 2 + c];
                    loss += error * error;
                    upstream[c] = 2 * error;
                }
                double rmsInverse = 1 / Math.sqrt((affine[0] * affine[0] + affine[1] * affine[1]) / 2 + 1);
                double dot = (upstream[0] * parameter[3][0] * affine[0]
                        + upstream[1] * parameter[3][1] * affine[1]) / 2;
                double[] normalizedGradient = new double[2];
                for (int c = 0; c < 2; c++) {
                    gradient[3][c] += upstream[c] * affine[c] * rmsInverse;
                    double g = upstream[c] * parameter[3][c] * rmsInverse
                            - affine[c] * rmsInverse * rmsInverse * rmsInverse * dot;
                    gradient[1][c] += g * z[c];
                    gradient[2][c] += g;
                    normalizedGradient[c] = g * parameter[1][c];
                }
                double mean = (normalizedGradient[0] + normalizedGradient[1]) / 2;
                double centeredDot = (normalizedGradient[0] * z[0] + normalizedGradient[1] * z[1]) / 2;
                for (int c = 0; c < 2; c++) {
                    gradient[0][row + c] += inverse * (normalizedGradient[c] - mean - z[c] * centeredDot);
                }
            }
            step++;
            for (int p = 0; p < parameter.length; p++) {
                for (int c = 0; c < parameter[p].length; c++) {
                    double g = gradient[p][c];
                    first[p][c] = .5 * first[p][c] + .5 * g;
                    second[p][c] = .75 * second[p][c] + .25 * g * g;
                    double correctedFirst = first[p][c] / (1 - Math.pow(.5, step));
                    double correctedSecond = second[p][c] / (1 - Math.pow(.75, step));
                    parameter[p][c] = parameter[p][c] * (1 - .05 * .1)
                            - .05 * correctedFirst / (Math.sqrt(correctedSecond) + .2);
                }
            }
            if (++finiteSteps == 2) {
                scale = Math.min(64, scale * 2);
                finiteSteps = 0;
            }
            return loss;
        }

        void skip() {
            scale = Math.max(1, scale * .5);
            finiteSteps = 0;
        }

        void assertState(StateSnapshot state) {
            for (int p = 0; p < PARAMETERS.length; p++) {
                assertValues(state, PARAMETERS[p], parameter[p]);
                assertValues(state, "optimizer/adamw/first/" + PARAMETERS[p], first[p]);
                assertValues(state, "optimizer/adamw/second/" + PARAMETERS[p], second[p]);
            }
            assertCounter(state, "optimizer/adamw/step", step);
            assertCounter(state, "training/loss_scale/finite_steps", finiteSteps);
            assertArrayEquals(new double[]{scale}, read(bytes(state, "training/loss_scale/scale")), 0);
        }
    }

    private static double[] lookup(double[] table, long[] ids) {
        double[] output = new double[ids.length * 2];
        for (int token = 0; token < ids.length; token++) {
            System.arraycopy(table, (int) ids[token] * 2, output, token * 2, 2);
        }
        return output;
    }

    private static byte[] floats(double... values) {
        var buffer = ByteBuffer.allocate(Float.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putFloat((float) value);
        return buffer.array();
    }

    private static double[] read(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer();
        double[] values = new double[buffer.remaining()];
        for (int i = 0; i < values.length; i++) values[i] = buffer.get();
        return values;
    }

    private static byte[] indices(DataType type, long... values) {
        int width = type == DataType.INT32 ? Integer.BYTES : Long.BYTES;
        var buffer = ByteBuffer.allocate(width * values.length).order(ByteOrder.nativeOrder());
        for (long value : values) {
            if (type == DataType.INT32) buffer.putInt(Math.toIntExact(value));
            else buffer.putLong(value);
        }
        return buffer.array();
    }

    private static void assertCounter(StateSnapshot snapshot, String name, long expected) {
        assertEquals(expected, ByteBuffer.wrap(bytes(snapshot, name)).order(ByteOrder.nativeOrder()).getLong(), name);
    }

    private static void assertValues(StateSnapshot snapshot, String name, double[] expected) {
        assertArrayEquals(expected, read(bytes(snapshot, name)), TOLERANCE, name);
    }

    private static byte[] bytes(StateSnapshot state, String name) { return state.data(name).toArray(JAVA_BYTE); }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
        }
    }
}
