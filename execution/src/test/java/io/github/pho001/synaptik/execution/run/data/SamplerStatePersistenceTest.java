package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class SamplerStatePersistenceTest {
    private static final long SEED = 0xFEDCBA9876543210L;
    private static final int BATCH_SIZE = 2;
    private static final int SAMPLES = 6;
    private static final int SAVE_AFTER = SAMPLES / BATCH_SIZE + 1;
    private static final TensorDescriptor SAMPLE = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
    private static final TensorDescriptor BATCH = new TensorDescriptor(DataType.FLOAT64, Shape.of(BATCH_SIZE, 1));

    @TempDir Path directory;

    @ParameterizedTest
    @EnumSource(Provider.class)
    void goldenSamplerPayloadAndMalformedRestoreAreAtomic(Provider provider) throws IOException {
        Path file = batchFile(provider);
        for (boolean shuffled : new boolean[]{false, true}) {
            byte[] golden = goldenPayload(shuffled);
            try (var source = open(provider, file, SEED, shuffled, 2);
                 var restored = open(provider, file, -SEED, !shuffled, 0)) {
                var start = source.snapshot();
                assertEquals(0, start.epoch());
                assertEquals(0, start.position());
                assertArrayEquals(golden, start.payload());
                assertNotNull(source.peek());
                assertEquals(start, source.snapshot());
                source.advance();
                var confirmed = source.snapshot();
                assertEquals(0, confirmed.epoch());
                assertEquals(1, confirmed.position());
                assertArrayEquals(golden, confirmed.payload());
                var cached = source.peek();
                assertNotNull(cached);

                for (String bad : List.of("00000001fedcba9876543210",                  // short
                        "00000001fedcba98765432100000",                               // extra
                        "00000002fedcba987654321000",                                 // version 2
                        "00000001fedcba987654321002", "00000001fedcba9876543210ff")) { // flag
                    var invalid = new BatchSourceState(confirmed.kind(), confirmed.identity(), 1, 0,
                            HexFormat.of().parseHex(bad));
                    assertThrows(IllegalArgumentException.class, () -> source.restore(invalid), bad);
                    assertEquals(confirmed, source.snapshot(), bad);
                    assertSame(cached, source.peek(), bad);
                }

                restored.restore(new BatchSourceState(confirmed.kind(), confirmed.identity(), 0, 1, golden));
                assertEquals(confirmed, restored.snapshot());
                assertBatch(cached, restored.peek());
                source.advance();
                restored.advance();
                assertEquals(2, source.snapshot().position());
                assertEquals(source.snapshot(), restored.snapshot());
                assertArrayEquals(golden, source.snapshot().payload());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(Provider.class)
    void runningSynmodelCheckpointResumesExactBatchAndTrainingState(Provider provider) throws Exception {
        Path file = batchFile(provider);
        Path modelFile = directory.resolve("training.synmodel");
        var saved = new AtomicReference<CompletableFuture<Path>>();
        try (var runtime = XlaBackend.open();
             var source = new RecordingSource(open(provider, file, SEED, true, 2))) {
            RunCheckpoint expected;
            try (var runner = TrainingRunner.create(runtime, initial(runtime), source, null,
                    RunOptions.epochs(2), new RunTrace())) {
                source.onAdvance = () -> {
                    if (source.consumed.size() == SAVE_AFTER) saved.set(runner.saveRun(modelFile));
                };
                runner.run();
                assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
                expected = runner.checkpoint();
            }
            assertNotNull(saved.get());
            saved.get().join();
            var checkpoint = RunFiles.load(modelFile);
            assertEquals(SAVE_AFTER, checkpoint.progress().completedBatches());
            assertEquals(1, checkpoint.source().epoch());
            assertEquals(1, checkpoint.source().position());
            assertArrayEquals(goldenPayload(true), checkpoint.source().payload());

            try (var reopened = open(provider, file, -SEED, false, 0);
                 var runner = TrainingRunner.resume(runtime, checkpoint, reopened, null, new RunTrace())) {
                assertEquals(checkpoint.source(), reopened.snapshot());
                assertBatch(source.consumed.get(SAVE_AFTER), reopened.peek());
                assertEquals(checkpoint.source(), reopened.snapshot());
                runner.run();
                assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
                var actual = runner.checkpoint();
                assertEquals(expected.source(), actual.source());
                assertEquals(expected.progress().completedBatches(), actual.progress().completedBatches());
                assertEquals(expected.progress().completedExamples(), actual.progress().completedExamples());
                assertState(expected.model().state(), actual.model().state());
            }
        }
    }

    private static byte[] goldenPayload(boolean shuffled) {
        return HexFormat.of().parseHex(shuffled ? "00000001fedcba987654321001" : "00000001fedcba987654321000");
    }

    private Path batchFile(Provider provider) throws IOException {
        Path path = directory.resolve("corpus.batches");
        if (provider == Provider.FILE) {
            var batches = new ArrayList<TrainingBatch>();
            try (var source = open(Provider.MEMORY, path, SEED, false, 0)) {
                TrainingBatch batch;
                while ((batch = source.peek()) != null) {
                    batches.add(batch);
                    source.advance();
                }
            }
            BatchFiles.save(path, batches);
        }
        return path;
    }

    private static BatchSource open(Provider provider, Path file, long seed, boolean shuffled, int prefetch)
            throws IOException {
        if (provider == Provider.FILE) return BatchFiles.open(file, seed, shuffled);
        var dataset = Datasets.indexed(SAMPLES, "sampler-persistence-corpus", (index, context) -> List.of(
                HostValue.doubles(SAMPLE.shape(), .25 + .125 * index),
                HostValue.doubles(SAMPLE.shape(), .5 + .25 * (index % 3))));
        if (provider == Provider.MEMORY) {
            var builder = BatchSources.from(dataset).batchSize(BATCH_SIZE).lastBatch(LastBatch.REQUIRE_FULL).shuffle(seed);
            return (shuffled ? builder : builder.ordered()).build();
        }
        var builder = BatchSources.lazy(dataset).sampleDescriptors(List.of(SAMPLE, SAMPLE)).batchSize(BATCH_SIZE)
                .lastBatch(LastBatch.REQUIRE_FULL).prefetch(prefetch).shuffle(seed);
        return (shuffled ? builder : builder.ordered()).build();
    }

    private static ModelArtifact initial(DeviceRuntime runtime) {
        var model = Model.builder().input(BATCH).precision(PrecisionPolicy.FLOAT64).seed(17).linear(1).build();
        try (var session = Execution.on(runtime).training(model).objective(BATCH, (prediction, target) -> {
            var error = prediction.sub(target);
            return error.mul(error).sum();
        }).optimizer(new Adam(.02, .5, .75, .01, 0)).compile()) {
            return session.artifact();
        }
    }

    private static void assertBatch(TrainingBatch expected, TrainingBatch actual) {
        assertNotNull(actual);
        assertEquals(expected.examples(), actual.examples());
        assertEquals(expected.inputs().size(), actual.inputs().size());
        for (int i = 0; i < expected.inputs().size(); i++) {
            var a = expected.inputs().get(i);
            var b = actual.inputs().get(i);
            assertEquals(a.descriptor(), b.descriptor());
            assertArrayEquals(a.toByteArray(), b.toByteArray());
        }
    }

    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            String name = entry.name();
            assertArrayEquals(expected.data(name).toArray(JAVA_BYTE), actual.data(name).toArray(JAVA_BYTE), name);
        }
    }

    private enum Provider { FILE, MEMORY, LAZY }

    private static final class RecordingSource implements BatchSource {
        private final BatchSource delegate;
        private final List<TrainingBatch> consumed = new ArrayList<>();
        private TrainingBatch current;
        private Runnable onAdvance = () -> {};

        RecordingSource(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return current = delegate.peek(); }
        @Override public void advance() {
            delegate.advance();
            consumed.add(current);
            current = null;
            onAdvance.run();
        }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
