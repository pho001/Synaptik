package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.embedding.EmbeddingRow;
import io.github.pho001.synaptik.execution.embedding.EmbeddingSources;
import io.github.pho001.synaptik.execution.embedding.MissingTokens;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.execution.run.data.MemoryBatchSource;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.EmbeddingBuilder;
import io.github.pho001.synaptik.nn.layers.EmbeddingWeights;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

/** Actual native lookup, optimization and persistence consumers of host-loaded pretrained state. */
class PretrainedEmbeddingExecutionTest {
    private static final float[] TABLE = {0, 0, 7, 9, 3, 4, 1, 2, 7, 9};
    @TempDir Path directory;

    @Test void reorderedReservedAndOovLookupsExecuteInEveryCanonicalPrecisionAndIntegerType() throws Exception {
        Path source = directory.resolve("precision.txt");
        Files.writeString(source, "a 1.0003 2.1251\nunused 100 200\nb 3.0627 4.0007\n<unk> 7.0313 9.0003\n");
        EmbeddingWeights weights = EmbeddingSources.glove(source)
                .alignTo(WhitespaceTokenizer.of(List.of("b", "a", "missing")))
                .unknown(EmbeddingRow.fromToken("<unk>")).missingTokens(MissingTokens.USE_UNKNOWN).load();
        float[] expectedTable = {0, 0, 7.0313f, 9.0003f, 3.0627f, 4.0007f, 1.0003f, 2.1251f, 7.0313f, 9.0003f};
        for (PrecisionPolicy precision : PrecisionPolicy.values()) {
            for (DataType ids : List.of(DataType.INT32, DataType.INT64)) {
                var descriptor = new TensorDescriptor(ids, Shape.of(5));
                Model model = EmbeddingBuilder.pretrained("tokens", descriptor, weights)
                        .precision(precision).trainable(false).build();
                assertEquals(precision.parameterType(), model.schema().entries().getFirst().descriptor().dataType());
                assertTrue(model.trainableParameters().isEmpty());
                try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(model).compile()) {
                    HostValue input = ids == DataType.INT64 ? HostValue.longs(Shape.of(5), 3, 0, 4, 1, 2)
                            : HostValue.ints(Shape.of(5), 3, 0, 4, 1, 2);
                    HostValue output = session.run(List.of(input)).getFirst();
                    assertEquals(precision.parameterType(), output.descriptor().dataType());
                    assertArrayEquals(converted(precision, new float[]{1.0003f, 2.1251f, 0, 0,
                            7.0313f, 9.0003f, 7.0313f, 9.0003f, 3.0627f, 4.0007f}), numbers(output), 0);
                    assertArrayEquals(converted(precision, expectedTable),
                            numbers(session.snapshot(), model.parameters().getFirst()), 0);
                }
            }
        }
    }

    @Test void frozenTableStaysBitExactWhileHeadUpdates() throws Exception { trainingSelection(false, false, false); }
    @Test void explicitFineTuningUpdatesOnlyLookedUpRows() throws Exception { trainingSelection(true, false, false); }
    @Test void explicitTrainingParameterSelectionCanUnfreezeTheTable() throws Exception { trainingSelection(false, true, false); }
    @Test void immutableModelSelectionCanUnfreezeTheTable() throws Exception { trainingSelection(false, false, true); }

    private void trainingSelection(boolean trainable, boolean override, boolean modelOverride) throws Exception {
        Model model = classifier(weights(), trainable);
        if (modelOverride) model = model.withTrainableParameters(model.parameters());
        String table = model.parameters().getFirst();
        String head = model.parameters().getLast();
        boolean updatesTable = trainable || override || modelOverride;
        assertEquals(updatesTable && !override ? model.parameters() : List.of(head), model.trainableParameters());
        StateSnapshot initial = initial(model);
        try (var runtime = XlaBackend.open()) {
            var builder = regression(Execution.on(runtime), model).initialState(initial);
            if (override) builder.parameters(model.parameters());
            try (var session = builder.compile()) {
                assertEquals(updatesTable ? model.parameters() : List.of(head), session.parameters());
                assertEquals(305, session.run(batch()).toFloatArray()[0], 1e-5);
                StateSnapshot after = session.snapshot();
                assertArrayEquals(new double[]{-1.66, -2.44}, numbers(after, head), 1e-5);
                if (updatesTable) {
                    assertArrayEquals(new double[]{0, 0, 7, 9, 2.86, 3.86, 1, 2, 6.68, 8.68}, numbers(after, table), 1e-5);
                    // OOV row 4 starts as an UNK copy but training must not mutate unused UNK row 1.
                    assertArrayEquals(new double[]{7, 9}, Arrays.copyOfRange(numbers(after, table), 2, 4), 0);
                } else {
                    assertArrayEquals(bytes(initial, table), bytes(after, table));
                }
            }
        }
    }

    @Test void sharedEmbeddingIdentityIsFrozenByEitherChildRegardlessOfImportOrder() throws Exception {
        EmbeddingWeights weights = weights();
        for (boolean frozenFirst : List.of(false, true)) {
            // Route the second lookup through UNK, whose nonzero values supply a head gradient.
            Model shared = EmbeddingBuilder.pretrained("shared", new TensorDescriptor(DataType.INT64, Shape.of(2)), weights)
                    .build();
            Model frozen = shared.withTrainableParameters(List.of())
                    .then(value -> value.add(ScalarValue.float32(1)));
            Model first = frozenFirst ? frozen : shared;
            Model second = frozenFirst ? shared : frozen;
            Model model = Model.builder().input(shared.inputDescriptor())
                    .then("first", first)
                    .then(value -> value.sum(1).cast(DataType.INT64).mul(ScalarValue.int64(0)).add(ScalarValue.int64(1)))
                    .then("second", second).linear(1, false).build();
            assertEquals(2, model.parameters().size(), "A shared identity must have only one canonical table");
            String table = model.parameters().getFirst();
            String head = model.parameters().getLast();
            assertEquals(List.of(head), model.trainableParameters());
            StateSnapshot initial = initial(model);
            try (var runtime = XlaBackend.open(); var session = regression(Execution.on(runtime), model)
                    .initialState(initial).compile()) {
                session.run(batch());
                StateSnapshot after = session.snapshot();
                assertArrayEquals(bytes(initial, table), bytes(after, table));
                assertFalse(Arrays.equals(bytes(initial, head), bytes(after, head)));
            }
        }
    }

    @Test void savedTrainingInferenceAndRawCheckpointResumeWithoutTheSourceFile() throws Exception {
        EmbeddingWeights weights = weights();
        Files.delete(directory.resolve("vectors.txt"));
        Model model = classifier(weights, false); // Building, initialization and compilation cannot reopen the source.
        String table = model.parameters().getFirst();
        Path full = directory.resolve("trained.synmodel");
        Path inference = directory.resolve("inference.synmodel");
        Path checkpoint = directory.resolve("training.synstate");
        StateSnapshot saved;
        StateSnapshot expected;
        byte[] expectedLoss;
        byte[] prediction;
        try (var runtime = XlaBackend.open(); var session = regression(Execution.on(runtime), model)
                .initialState(initial(model)).compile()) {
            session.run(batch());
            saved = session.snapshot();
            session.save(full);
            session.saveInference(inference);
            Checkpoint.save(checkpoint, saved);
            try (var input = runtime.upload(model.inputDescriptor(), batch().getFirst().data());
                 var result = session.infer(List.of(input))) {
                prediction = result.outputs().getFirst().toHost();
            }
            expectedLoss = session.run(batch()).toByteArray();
            expected = session.snapshot();
        }
        try (var runtime = XlaBackend.open();
             var resumed = Execution.on(runtime).load(full).compileTraining();
             var loaded = Execution.on(runtime).load(inference).compileInference();
             var raw = regression(Execution.on(runtime), classifier(weights, false))
                     .resume(Checkpoint.load(checkpoint, saved.schema())).compile()) {
            assertEquals(model.trainableParameters(), resumed.parameters());
            assertSnapshot(saved, resumed.snapshot());
            assertArrayEquals(asDoubles(TABLE), numbers(loaded.snapshot(), table), 0);
            assertArrayEquals(prediction, loaded.run(List.of(batch().getFirst())).getFirst().toByteArray());
            assertArrayEquals(expectedLoss, resumed.run(batch()).toByteArray());
            assertArrayEquals(expectedLoss, raw.run(batch()).toByteArray());
            assertSnapshot(expected, resumed.snapshot());
            assertSnapshot(expected, raw.snapshot());
        }
    }

    @Test void savedRunRetainsFrozenTableAndSelectedParametersAndContinuesWithoutSource() throws Exception {
        Model model = classifier(weights(), false);
        String table = model.parameters().getFirst();
        Path path = directory.resolve("embedding.synmodel");
        StateSnapshot expected;
        StateSnapshot saved;
        try (var runtime = XlaBackend.open(); var source = batches()) {
            var session = regression(Execution.on(runtime), model).initialState(initial(model)).compile();
            try {
                session.run(batch());
                try (var runner = TrainingRunner.create(session, source, RunOptions.epochs(2))) {
                    saved = runner.modelArtifact().state();
                    RunFiles.save(path, runner.checkpoint());
                    runner.run();
                    expected = runner.modelArtifact().state();
                }
            } finally {
                session.close();
            }
        }
        Files.delete(directory.resolve("vectors.txt"));
        var checkpoint = RunFiles.load(path);
        assertArrayEquals(asDoubles(TABLE), numbers(checkpoint.model().state(), table), 0);
        try (var runtime = XlaBackend.open(); var source = batches();
             var runner = TrainingRunner.resume(runtime, checkpoint, source, new RunTrace())) {
            assertSnapshot(saved, runner.modelArtifact().state());
            runner.run();
            assertSnapshot(expected, runner.modelArtifact().state());
            try (var loaded = Execution.on(runtime).load(runner.modelArtifact()).compileTraining()) {
                assertEquals(model.trainableParameters(), loaded.parameters());
                assertArrayEquals(asDoubles(TABLE), numbers(loaded.snapshot(), table), 0);
            }
        }
    }

    private EmbeddingWeights weights() throws IOException {
        Path path = directory.resolve("vectors.txt");
        Files.writeString(path, "a 1 2\nunused 100 200\nb 3 4\n<unk> 7 9\n");
        return EmbeddingSources.glove(path).alignTo(WhitespaceTokenizer.of(List.of("b", "a", "missing")))
                .unknown(EmbeddingRow.fromToken("<unk>")).missingTokens(MissingTokens.USE_UNKNOWN).load();
    }

    private static Model classifier(EmbeddingWeights weights, boolean trainable) {
        Model table = EmbeddingBuilder.pretrained("tokens", new TensorDescriptor(DataType.INT64, Shape.of(2)), weights)
                .trainable(trainable).build();
        return Model.builder().input(table.inputDescriptor()).then("embedding", table).linear(1, false).build();
    }

    private static StateSnapshot initial(Model model) {
        return model.initialState(Map.of(model.parameters().getLast(), HostValue.floats(Shape.of(2, 1), 1, 1).toByteArray()));
    }

    private static TrainingBuilder regression(Execution execution, Model model) {
        return execution.training(model).objective(model.outputDescriptor(), (prediction, truth) -> {
            var error = prediction.sub(truth);
            return error.mul(error).sum();
        }).optimizer(new Sgd(.01));
    }

    private static List<HostValue> batch() {
        return List.of(HostValue.longs(Shape.of(2), 4, 2), HostValue.floats(Shape.of(2, 1), 0, 0));
    }

    private static MemoryBatchSource batches() throws IOException {
        Dataset<List<HostValue>> dataset = new Dataset<>() {
            @Override public int size() { return 2; }
            @Override public List<HostValue> get(int index) {
                return List.of(HostValue.longs(Shape.scalar(), index == 0 ? 4 : 2), HostValue.floats(Shape.of(1), 0));
            }
        };
        return BatchSources.from(dataset).batchSize(2).lastBatch(LastBatch.DROP).ordered().build();
    }

    private static double[] numbers(StateSnapshot state, String name) {
        return numbers(HostValue.copyOf(state.schema().entry(name).descriptor(), bytes(state, name)));
    }

    private static double[] numbers(HostValue value) {
        DataType type = value.descriptor().dataType();
        var buffer = ByteBuffer.wrap(value.toByteArray()).order(ByteOrder.nativeOrder());
        double[] numbers = new double[buffer.remaining() / (type.bitWidth() / Byte.SIZE)];
        for (int i = 0; i < numbers.length; i++) {
            numbers[i] = switch (type) {
                case FLOAT64 -> buffer.getDouble();
                case FLOAT32 -> buffer.getFloat();
                case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
                case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
                default -> throw new AssertionError("Unexpected embedding dtype: " + type);
            };
        }
        return numbers;
    }

    private static double[] asDoubles(float[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) result[i] = values[i];
        return result;
    }

    private static double[] converted(PrecisionPolicy policy, float[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = switch (policy.parameterType()) {
                case FLOAT16 -> Float16Bits.toFloat(Float16Bits.fromFloat(values[i]));
                case BFLOAT16 -> BFloat16Bits.toFloat(BFloat16Bits.fromFloat(values[i]));
                default -> values[i];
            };
        }
        return result;
    }
    private static byte[] bytes(StateSnapshot state, String name) { return state.data(name).toArray(JAVA_BYTE); }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
        }
    }
}
