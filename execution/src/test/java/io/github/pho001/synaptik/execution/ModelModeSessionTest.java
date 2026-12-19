package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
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
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class ModelModeSessionTest {
    private static final long STREAM_STEP = 0x9E3779B97F4A7C15L;
    private static final Shape BATCH = Shape.of(2, 1);
    private static final TensorDescriptor INDEX = new TensorDescriptor(DataType.INT64, Shape.of(1));
    @TempDir Path directory;

    @Test
    void batchNormUsesBatchStatisticsForGradientsAndCurrentRunningStatisticsForInference() {
        for (var policy : List.of(PrecisionPolicy.FLOAT64, PrecisionPolicy.FLOAT32)) {
            DataType type = policy.parameterType();
            Model model = Model.builder().input(type, 2, 1).precision(policy)
                    .named("encoder/norm").batchNorm(1, .25, 1).build();
            double tolerance = type == DataType.FLOAT64 ? 1e-12 : 2e-6;
            try (var runtime = XlaBackend.open();
                 var session = Execution.on(runtime).training(model)
                         .objective(model.outputDescriptor(), (prediction, target) -> {
                             Tensor error = prediction.sub(target);
                             return error.mul(error).sum();
                         }).optimizer(new Sgd(.125)).compile()) {
                double scale = 1, bias = 0, mean = 0, variance = 1;
                for (double[] batch : new double[][]{{1, 3}, {3, 7}}) {
                    double center = (batch[0] + batch[1]) / 2;
                    double population = Math.pow(batch[1] - batch[0], 2) / 4;
                    double z = (batch[1] - center) / Math.sqrt(population + 1);
                    double leftError = -scale * z + bias;
                    double rightError = scale * z + bias - 1;
                    double expectedLoss = leftError * leftError + rightError * rightError;
                    double actualLoss = read(session.run(List.of(value(type, BATCH, batch),
                            value(type, BATCH, 0, 1))).toByteArray(), type)[0];
                    assertEquals(expectedLoss, actualLoss, tolerance, policy.name());
                    scale -= .125 * (2 * z * (rightError - leftError));
                    bias -= .125 * (2 * (leftError + rightError));
                    mean = .75 * mean + .25 * center;
                    variance = .75 * variance + .25 * population * 2;
                    StateSnapshot state = session.modelSnapshot();
                    assertNumber(state, "encoder/norm/scale", scale, tolerance);
                    assertNumber(state, "encoder/norm/bias", bias, tolerance);
                    assertNumber(state, "encoder/norm/runningMean", mean, tolerance);
                    assertNumber(state, "encoder/norm/runningVariance", variance, tolerance);
                    assertInference(runtime, session, model, batch,
                            new double[]{(batch[0] - mean) / Math.sqrt(variance + 1) * scale + bias,
                                    (batch[1] - mean) / Math.sqrt(variance + 1) * scale + bias}, tolerance);
                }
            }
        }
    }

    @Test
    void dropoutStreamsAdvanceDeterministicallyWhileInferenceUsesCurrentWeightsWithoutAdvancingEitherStream() {
        double[] data = {1, 2, 1, 2, 1, 2, 1, 2};
        for (var policy : List.of(PrecisionPolicy.MIXED_FLOAT16, PrecisionPolicy.MIXED_BFLOAT16)) {
            DataType type = policy.parameterType();
            Tensor weight = Tensor.input(type, Shape.of(1, 1));
            Model model = Model.builder().input(type, 8, 1).precision(policy).seed(123)
                    .linear(weight).dropout(.5).dropout(0).build();
            StateSnapshot initial = model.initialState(Map.of("layers/0/weight", encode(type, 2)));
            long key = 123 + STREAM_STEP;
            long identityKey = 123 + STREAM_STEP * 2;
            assertArrayEquals(new long[]{key, 0}, longs(bytes(initial, "layers/1/rng")));
            assertArrayEquals(new long[]{identityKey, 0}, longs(bytes(initial, "layers/2/rng")));
            DataType objectiveType = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
            var target = new TensorDescriptor(objectiveType, Shape.scalar());
            try (var runtime = XlaBackend.open();
                 var session = Execution.on(runtime).training(model)
                         .objective(target, (prediction, ignored) -> prediction.cast(objectiveType).sum().mul(ignored))
                         .optimizer(new Sgd(1.0 / 128)).initialState(initial).compile();
                 var input = runtime.upload(model.inputDescriptor(), encode(type, data));
                 var gain = runtime.upload(target, encode(objectiveType, 1))) {
                double currentWeight = 2;
                for (int iteration = 0; iteration < 3; iteration++) {
                    double gradient = 0;
                    for (int lane = 0; lane < data.length; lane++) {
                        if (keep(key, (long) iteration * data.length + lane)) gradient += 2 * data[lane];
                    }
                    try (var result = session.step(List.of(input, gain))) {
                        assertEquals(currentWeight * gradient, read(result.loss().toHost(), objectiveType)[0], 0,
                                policy.name());
                    }
                    currentWeight -= gradient / 128;
                    StateSnapshot state = session.modelSnapshot();
                    assertNumber(state, "layers/0/weight", currentWeight, 0);
                    long nextCounter = (long) (iteration + 1) * data.length;
                    assertArrayEquals(new long[]{key, nextCounter}, longs(bytes(state, "layers/1/rng")));
                    assertArrayEquals(new long[]{identityKey, nextCounter}, longs(bytes(state, "layers/2/rng")));
                    double[] expected = new double[data.length];
                    for (int lane = 0; lane < data.length; lane++) expected[lane] = data[lane] * currentWeight;
                    StateSnapshot beforeInference = session.snapshot();
                    try (var result = session.infer(List.of(input))) {
                        assertArrayEquals(expected, read(result.outputs().getFirst().toHost(),
                                model.outputDescriptor().dataType()), 0, policy.name());
                    }
                    assertSnapshot(beforeInference, session.snapshot());
                }
            }
        }
    }

    @Test
    void mixedLinearBatchNormDropoutCommitsExactGradientsAndScalerSkipStillAdvancesModelBuffersAndRng() {
        for (var policy : List.of(PrecisionPolicy.MIXED_FLOAT16, PrecisionPolicy.MIXED_BFLOAT16)) {
            Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
            Model model = Model.builder().input(DataType.FLOAT32, 2, 1).precision(policy).seed(-2 * STREAM_STEP)
                    .linear(weight).batchNorm(1, .25, 3).dropout(.5).build();
            StateSnapshot initial = model.initialState(Map.of("layers/0/weight", encode(DataType.FLOAT32, 1)));
            try (var runtime = XlaBackend.open();
                 var session = Execution.on(runtime).training(model)
                         .objective(model.outputDescriptor(), (prediction, target) -> {
                             Tensor error = prediction.sub(target);
                             return error.mul(error).sum();
                         }).optimizer(new Sgd(.125))
                         .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64)).initialState(initial).compile()) {
                double leftMask = keep(0, 0) ? 2 : 0;
                double rightMask = keep(0, 1) ? 2 : 0;
                double leftError = -.5 * leftMask;
                double rightError = .5 * rightMask - 1;
                double leftGradient = 2 * leftError * leftMask;
                double rightGradient = 2 * rightError * rightMask;
                double nextWeight = 1 - .125 * .375 * (rightGradient - leftGradient);
                double nextScale = 1 - .125 * .5 * (rightGradient - leftGradient);
                double nextBias = -.125 * (leftGradient + rightGradient);
                HostValue loss = session.run(List.of(value(DataType.FLOAT32, BATCH, -1, 1),
                        value(DataType.FLOAT32, BATCH, 0, 1)));
                assertEquals(leftError * leftError + rightError * rightError, loss.toFloatArray()[0], 0);
                StateSnapshot beforeSkip = session.snapshot();
                assertNumber(beforeSkip, "layers/0/weight", nextWeight, 0);
                assertNumber(beforeSkip, "layers/1/scale", nextScale, 0);
                assertNumber(beforeSkip, "layers/1/bias", nextBias, 0);
                assertNumber(beforeSkip, "layers/1/runningMean", 0, 0);
                assertNumber(beforeSkip, "layers/1/runningVariance", 1.25, 0);
                assertNumber(beforeSkip, "training/loss_scale/scale", 8, 0);
                assertArrayEquals(new long[]{1}, longs(bytes(beforeSkip, "training/loss_scale/finite_steps")));
                assertArrayEquals(new long[]{0, 2}, longs(bytes(beforeSkip, "layers/2/rng")));
                assertArrayEquals(new long[]{1}, longs(bytes(beforeSkip, "optimizer/sgd/step")));
                double denominator = Math.sqrt(1.25 + 3);
                assertInference(runtime, session, model, new double[]{-1, 1},
                        new double[]{-nextWeight / denominator * nextScale + nextBias,
                                nextWeight / denominator * nextScale + nextBias}, 2e-6);

                HostValue overflow = session.run(List.of(value(DataType.FLOAT32, BATCH, -1, 1),
                        value(DataType.FLOAT32, BATCH, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY)));
                assertEquals(Float.POSITIVE_INFINITY, overflow.toFloatArray()[0]);
                StateSnapshot skipped = session.snapshot();
                for (var entry : beforeSkip.schema().entries()) {
                    if (entry.name().startsWith("optimizer/") || model.parameters().contains(entry.name())) {
                        assertArrayEquals(bytes(beforeSkip, entry.name()), bytes(skipped, entry.name()), entry.name());
                    }
                }
                assertNumber(skipped, "training/loss_scale/scale", 4, 0);
                assertArrayEquals(new long[]{0}, longs(bytes(skipped, "training/loss_scale/finite_steps")));
                assertArrayEquals(new long[]{0, 4}, longs(bytes(skipped, "layers/2/rng")));
                double nextVariance = .75 * 1.25 + .5 * nextWeight * nextWeight;
                assertNumber(skipped, "layers/1/runningMean", 0, 0);
                assertNumber(skipped, "layers/1/runningVariance", nextVariance, 0);
                denominator = Math.sqrt(nextVariance + 3);
                assertInference(runtime, session, model, new double[]{-1, 1},
                        new double[]{-nextWeight / denominator * nextScale + nextBias,
                                nextWeight / denominator * nextScale + nextBias}, 2e-6);
            }
        }
    }

    @Test
    void rebuiltCheckpointRestoresOptimizerScalerWrappedRngAndRunningStatsAndCheckedFailurePublishesNothing() throws Exception {
        long key = Long.MIN_VALUE + 17;
        long initialCounter = Long.MAX_VALUE - 2;
        Model model = checkpointModel();
        StateSnapshot initial = model.initialState(Map.of("layers/0/runningMean", encode(DataType.FLOAT64, 10),
                "layers/0/runningVariance", encode(DataType.FLOAT64, 4),
                "layers/1/rng", encodeLongs(key, initialCounter)));
        double[][] batches = {{1, 3}, {2, 6}, {3, 7}, {-1, 5}};
        int[] rows = {0, 1, 1, 0};
        var oracle = new AdamOracle(key, initialCounter);
        StateSnapshot saved;
        StateSnapshot expected;
        byte[][] continuationLoss = new byte[2][];
        try (var runtime = XlaBackend.open();
             var session = checkpointTraining(Execution.on(runtime), model).initialState(initial).compile()) {
            for (int i = 0; i < 2; i++) assertAdamStep(runtime, session, model, oracle, batches[i], rows[i]);
            saved = session.snapshot();
            Path file = directory.resolve("stateful-model.synstate");
            Checkpoint.save(file, saved);
            saved = Checkpoint.load(file, saved.schema());
            assertSnapshot(saved, session.snapshot());
            try (var input = runtime.upload(model.inputDescriptor(), encode(DataType.FLOAT64, batches[2]));
                 var invalid = runtime.upload(INDEX, encodeLongs(-1))) {
                assertThrows(IllegalArgumentException.class, () -> session.step(List.of(input, invalid)));
            }
            assertSnapshot(saved, session.snapshot());
            assertThrows(IllegalArgumentException.class, () -> session.restore(session.modelSnapshot()));
            assertSnapshot(saved, session.snapshot());
            for (int i = 2; i < 4; i++) {
                continuationLoss[i - 2] = assertAdamStep(runtime, session, model, oracle, batches[i], rows[i]);
            }
            expected = session.snapshot();
        }
        // Neither the original model graph, session, nor runtime is reused by the continuation.
        Model rebuilt = checkpointModel();
        try (var runtime = XlaBackend.open();
             var resumed = checkpointTraining(Execution.on(runtime), rebuilt).resume(saved).compile()) {
            assertSnapshot(saved, resumed.snapshot());
            for (int replay = 0; replay < 2; replay++) {
                for (int i = 2; i < 4; i++) {
                    HostValue loss = resumed.run(List.of(value(DataType.FLOAT64, BATCH, batches[i]),
                            HostValue.copyOf(INDEX, encodeLongs(rows[i]))));
                    assertArrayEquals(continuationLoss[i - 2], loss.toByteArray());
                }
                assertSnapshot(expected, resumed.snapshot());
                assertInference(runtime, resumed, rebuilt, batches[3], oracle.inference(batches[3]), 1e-12);
                resumed.restore(saved);
                assertSnapshot(saved, resumed.snapshot());
            }
        }
    }

    private static Model checkpointModel() {
        return Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64).seed(19)
                .batchNorm(1, .25, 1).dropout(.5).build();
    }

    private static TrainingBuilder checkpointTraining(Execution execution, Model model) {
        return execution.training(model).objective(INDEX, (prediction, index) -> prediction.gather(index, 0).sum())
                .optimizer(new AdamW(.05, .5, .75, .2, .1))
                .lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64));
    }

    private static byte[] assertAdamStep(DeviceRuntime runtime, TrainingSession session, Model model,
                                         AdamOracle oracle, double[] batch, int row) {
        double loss = oracle.step(batch, row);
        HostValue actual = session.run(List.of(value(DataType.FLOAT64, BATCH, batch),
                HostValue.copyOf(INDEX, encodeLongs(row))));
        assertEquals(loss, actual.toDoubleArray()[0], 1e-12);
        oracle.assertState(session.snapshot());
        assertInference(runtime, session, model, batch, oracle.inference(batch), 1e-12);
        return actual.toByteArray();
    }

    private static final class AdamOracle {
        final long key;
        long counter;
        int step;
        double mean = 10, variance = 4;
        final double[] parameter = {1, 0};
        final double[] first = new double[2];
        final double[] second = new double[2];

        AdamOracle(long key, long counter) { this.key = key; this.counter = counter; }

        double step(double[] batch, int row) {
            double center = (batch[0] + batch[1]) / 2;
            double population = Math.pow(batch[1] - batch[0], 2) / 4;
            double normalized = (batch[row] - center) / Math.sqrt(population + 1);
            double mask = keep(key, counter + row) ? 2 : 0;
            double loss = (parameter[0] * normalized + parameter[1]) * mask;
            double[] gradient = {normalized * mask, mask};
            step++;
            for (int i = 0; i < 2; i++) {
                first[i] = first[i] * .5 + gradient[i] * .5;
                second[i] = second[i] * .75 + (gradient[i] * .25) * gradient[i];
                double correctedFirst = first[i] / (1 - Math.pow(.5, step));
                double correctedSecond = second[i] / (1 - Math.pow(.75, step));
                parameter[i] = parameter[i] * (1 - .05 * .1)
                        - correctedFirst * .05 / (Math.sqrt(correctedSecond) + .2);
            }
            mean = .75 * mean + .25 * center;
            variance = .75 * variance + .25 * population * 2;
            counter += 2;
            return loss;
        }

        double[] inference(double[] batch) {
            return new double[]{(batch[0] - mean) / Math.sqrt(variance + 1) * parameter[0] + parameter[1],
                    (batch[1] - mean) / Math.sqrt(variance + 1) * parameter[0] + parameter[1]};
        }

        void assertState(StateSnapshot state) {
            for (int i = 0; i < 2; i++) {
                String name = "layers/0/" + (i == 0 ? "scale" : "bias");
                assertNumber(state, name, parameter[i], 1e-12);
                assertNumber(state, "optimizer/adamw/first/" + name, first[i], 1e-12);
                assertNumber(state, "optimizer/adamw/second/" + name, second[i], 1e-12);
            }
            assertNumber(state, "layers/0/runningMean", mean, 1e-12);
            assertNumber(state, "layers/0/runningVariance", variance, 1e-12);
            assertArrayEquals(new long[]{key, counter}, longs(bytes(state, "layers/1/rng")));
            assertArrayEquals(new long[]{step}, longs(bytes(state, "optimizer/adamw/step")));
            assertNumber(state, "training/loss_scale/scale", Math.min(64, 8 * Math.pow(2, step / 2)), 0);
            assertArrayEquals(new long[]{step % 2}, longs(bytes(state, "training/loss_scale/finite_steps")));
        }
    }

    private static void assertInference(DeviceRuntime runtime, TrainingSession session, Model model,
                                        double[] input, double[] expected, double tolerance) {
        StateSnapshot before = session.snapshot();
        try (var data = runtime.upload(model.inputDescriptor(), encode(model.inputDescriptor().dataType(), input));
             var result = session.infer(List.of(data))) {
            assertArrayEquals(expected, read(result.outputs().getFirst().toHost(), model.outputDescriptor().dataType()), tolerance);
        }
        assertSnapshot(before, session.snapshot());
    }

    private static boolean keep(long key, long counter) {
        long z = key + STREAM_STEP * (counter + 1);
        z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
        z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
        z ^= z >>> 31;
        return (z >>> 11) * 0x1.0p-53 >= .5;
    }

    private static HostValue value(DataType type, Shape shape, double... values) {
        return HostValue.copyOf(new TensorDescriptor(type, shape), encode(type, values));
    }

    private static byte[] encode(DataType type, double... values) {
        int width = switch (type) {
            case FLOAT64 -> 8;
            case FLOAT32 -> 4;
            case FLOAT16, BFLOAT16 -> 2;
            default -> throw new IllegalArgumentException("Not a floating test dtype: " + type);
        };
        var buffer = ByteBuffer.allocate(width * values.length).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> buffer.putDouble(value);
                case FLOAT32 -> buffer.putFloat((float) value);
                case FLOAT16 -> buffer.putShort(Float16Bits.fromDouble(value));
                case BFLOAT16 -> buffer.putShort(BFloat16Bits.fromFloat((float) value));
                default -> throw new IllegalArgumentException("Not a floating test dtype: " + type);
            }
        }
        return buffer.array();
    }

    private static double[] read(byte[] bytes, DataType type) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        int width = type == DataType.FLOAT64 ? 8 : type == DataType.FLOAT32 ? 4 : 2;
        double[] values = new double[bytes.length / width];
        for (int i = 0; i < values.length; i++) {
            values[i] = switch (type) {
                case FLOAT64 -> buffer.getDouble();
                case FLOAT32 -> buffer.getFloat();
                case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
                case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
                default -> throw new IllegalArgumentException("Not a floating test dtype: " + type);
            };
        }
        return values;
    }

    private static byte[] encodeLongs(long... values) {
        var buffer = ByteBuffer.allocate(Long.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (long value : values) buffer.putLong(value);
        return buffer.array();
    }

    private static long[] longs(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asLongBuffer();
        long[] result = new long[buffer.remaining()];
        buffer.get(result);
        return result;
    }

    private static void assertNumber(StateSnapshot snapshot, String name, double expected, double tolerance) {
        assertEquals(expected, read(bytes(snapshot, name), snapshot.schema().entry(name).descriptor().dataType())[0], tolerance, name);
    }

    private static byte[] bytes(StateSnapshot state, String name) { return state.data(name).toArray(JAVA_BYTE); }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
        }
    }
}
