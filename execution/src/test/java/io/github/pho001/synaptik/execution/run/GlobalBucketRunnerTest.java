package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.*;
import io.github.pho001.synaptik.execution.run.data.*;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.*;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class GlobalBucketRunnerTest {
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void oneNativeStateGlobalAccumulationAndAllLazySamplersResumeAcrossBucketSwitches(boolean detachedSection) throws Exception {
        var captures = new AtomicInteger();
        ModelArtifact initial;
        RunCheckpoint expected;
        List<String> expectedTrain, expectedValidation;
        var options = RunOptions.epochs(3).accumulationSteps(4)
                .monitor(ValidationMonitor.minimize("loss").minDelta(1e6).patience(3))
                .reduceOnPlateau(ReduceLROnPlateau.minimize("loss").minDelta(1e6).patience(1).factor(.5).minRate(.0025));
        try (var runtime = XlaBackend.open(); var train = source(19, 0); var validation = source(29, 0)) {
            initial = initial(runtime, captures);
            try (var runner = TrainingRunner.create(runtime, initial, train, validation, options, new RunTrace())) {
                runner.run(); expected = runner.checkpoint();
                assertEquals(15, expected.progress().completedBatches());
                assertEquals(36, expected.progress().completedExamples());
                assertEquals(new AccumulationState(6, 0), expected.metrics().accumulation().orElseThrow());
                assertTrue(expected.model().program().dimensions().isEmpty());
            }
            expectedTrain = List.copyOf(train.consumed); expectedValidation = List.copyOf(validation.consumed);
        }
        int captured = captures.get();
        Path path = directory.resolve(detachedSection ? "global.run-section" : "global.synmodel");
        Path modelPath = directory.resolve("global.synmodel");
        var trainPrefix = new ArrayList<String>(); var validationPrefix = new ArrayList<String>();
        try (var runtime = XlaBackend.open(); var train = source(19, 2); var validation = source(29, 1);
             var runner = TrainingRunner.create(runtime, initial, train, validation, options, new RunTrace())) {
            train.onAdvance = () -> {
                var cursor = train.snapshot();
                if (cursor.epoch() == 1 && cursor.position() == 2) runner.requestStop();
            };
            runner.run();
            var checkpoint = runner.checkpoint();
            assertEquals(2, checkpoint.source().position());
            assertEquals(new AccumulationState(2, 2), checkpoint.metrics().accumulation().orElseThrow());
            if (detachedSection) {
                try (var output = Files.newOutputStream(path)) {
                    RunSectionCodec.writeTo(output, checkpoint, RunCheckpointLimits.defaults());
                }
                Artifacts.save(modelPath, checkpoint.model());
            } else {
                RunFiles.save(path, checkpoint);
            }
            trainPrefix.addAll(train.consumed); validationPrefix.addAll(validation.consumed);
        }
        RunCheckpoint restored;
        if (detachedSection) {
            var model = Artifacts.load(modelPath);
            try (var input = Files.newInputStream(path)) {
                restored = RunSectionCodec.readFrom(input, Files.size(path), model, RunCheckpointLimits.defaults());
            }
        } else {
            restored = RunFiles.load(path);
        }
        try (var runtime = XlaBackend.open(); var train = source(-999, 0); var validation = source(-777, 3);
             var runner = TrainingRunner.resume(runtime, restored, train, validation, new RunTrace())) {
            runner.run(); var actual = runner.checkpoint();
            assertState(expected.model().state(), actual.model().state());
            assertEquals(expected.source(), actual.source());
            assertEquals(expected.validationSource(), actual.validationSource());
            assertEquals(expected.metrics().stage(), actual.metrics().stage());
            assertEquals(expected.metrics().training(), actual.metrics().training());
            assertEquals(expected.metrics().lastEpoch(), actual.metrics().lastEpoch());
            assertEquals(expected.metrics().monitor(), actual.metrics().monitor());
            assertEquals(expected.metrics().learningRate(), actual.metrics().learningRate());
            assertEquals(expected.metrics().plateau(), actual.metrics().plateau());
            assertEquals(expected.metrics().accumulation(), actual.metrics().accumulation());
            var expectedValidationProgress = expected.metrics().validation().orElseThrow();
            var actualValidationProgress = actual.metrics().validation().orElseThrow();
            assertEquals(expectedValidationProgress.position(), actualValidationProgress.position());
            assertEquals(expectedValidationProgress.batchesPerEpoch(), actualValidationProgress.batchesPerEpoch());
            assertEquals(expectedValidationProgress.examplesPerEpoch(), actualValidationProgress.examplesPerEpoch());
            assertEquals(expectedValidationProgress.completedExamples(), actualValidationProgress.completedExamples());
            assertEquals(expectedValidationProgress.metrics(), actualValidationProgress.metrics());
            assertEquals(expected.progress().completedBatches(), actual.progress().completedBatches());
            assertEquals(expected.progress().completedExamples(), actual.progress().completedExamples());
            assertEquals(expected.progress().lastLoss(), actual.progress().lastLoss());
            assertEquals(expected.progress().epochLossSum(), actual.progress().epochLossSum());
            assertEquals(expected.progress().epochLossCount(), actual.progress().epochLossCount());
            trainPrefix.addAll(train.consumed); validationPrefix.addAll(validation.consumed);
            assertEquals(expectedTrain, trainPrefix); assertEquals(expectedValidation, validationPrefix);
            assertEquals(captured, captures.get(), "Specialization and reload must not recapture model/objective/AD");
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void resumesFixedTrainingAndBucketedValidationFromTheNextAcknowledgedBatch(boolean duringValidation) throws Exception {
        Files.writeString(directory.resolve("vocab.txt"), "a\nb\nc\n");
        var rows = new StringBuilder();
        var texts = List.of("a", "b c", "a b c", "c b a b");
        for (int i = 0; i < texts.size(); i++) {
            Files.writeString(directory.resolve(i + ".txt"), texts.get(i));
            rows.append(i).append(".txt\t").append(i + 1).append('\n');
        }
        Files.writeString(directory.resolve("rows.tsv"), rows);
        String common = """
                reader=text
                manifest=rows.tsv
                target.dtype=FLOAT64
                target.shape=1
                batch.size=1
                batch.last=REQUIRE_FULL
                text.vocabulary=vocab.txt
                text.padding=RIGHT
                text.truncate=REJECT
                shuffle=true
                seed=29
                """;
        var fixed = PipelineConfig.load(Files.writeString(directory.resolve("train.properties"), common + "text.length=4\n"));
        var buckets = PipelineConfig.load(Files.writeString(directory.resolve("valid.properties"), common + "text.buckets=2,4\n"));
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.INT64,
                        Shape.ofDimensions(new StaticDimension(1), new DynamicDimension("width"))))
                .precision(PrecisionPolicy.FLOAT64).cast(DataType.FLOAT64).sum(1, true).linear(1).build();
        var target = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1));
        var file = directory.resolve("partial.synmodel");
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).training(model)
                     .objective(target, (p, y) -> p.sub(y).mul(p.sub(y)).sum())
                     .metric("loss", (p, y) -> MetricValue.mean(p.sub(y).mul(p.sub(y))))
                     .optimizer(new Sgd(.001)).compile()) {
            var initial = session.artifact();
            var options = RunOptions.epochs(2);
            RunCheckpoint expected;
            var order = new ArrayList<String>();
            try (var train = new Recording(fixed.open()); var valid = new Recording(buckets.open());
                 var runner = TrainingRunner.create(runtime, initial, train, valid, options, new RunTrace())) {
                runner.run();
                expected = runner.checkpoint();
                order.addAll(train.consumed);
                order.addAll(valid.consumed);
            }
            var training = new ArrayList<String>();
            var validation = new ArrayList<String>();
            try (var train = new Recording(fixed.open()); var valid = new Recording(buckets.open());
                 var runner = TrainingRunner.create(runtime, initial, train, valid, options, new RunTrace())) {
                var active = duringValidation ? valid : train;
                active.onAdvance = runner::requestStop;
                runner.run();
                assertEquals(1, active.snapshot().position());
                RunFiles.save(file, runner.checkpoint());
                training.addAll(train.consumed);
                validation.addAll(valid.consumed);
            }
            var saved = RunFiles.load(file);
            assertEquals(duringValidation ? RunStage.VALIDATION : RunStage.TRAINING, saved.metrics().stage());
            try (var train = new Recording(fixed.open()); var valid = new Recording(buckets.open());
                 var runner = TrainingRunner.resume(runtime, saved, train, valid, new RunTrace())) {
                runner.run();
                var actual = runner.checkpoint();
                training.addAll(train.consumed);
                validation.addAll(valid.consumed);
                training.addAll(validation);
                assertEquals(order, training);
                assertEquals(expected.source(), actual.source());
                assertEquals(expected.validationSource(), actual.validationSource());
                assertState(expected.model().state(), actual.model().state());
            }
        }
    }

    private static ModelArtifact initial(DeviceRuntime runtime, AtomicInteger captures) {
        var descriptor = new TensorDescriptor(DataType.FLOAT64,
                Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(1)));
        var model = Model.builder().input(descriptor).precision(PrecisionPolicy.FLOAT64).seed(17)
                .linear(1).batchNorm(1, .25, 1).dropout(.25).build();
        try (var session = Execution.on(runtime).training(model).objective(descriptor, (p, y) -> {
                    captures.incrementAndGet(); var error = p.sub(y); return error.mul(error).sum();
                }).metric("loss", (p, y) -> { var error = p.sub(y); return MetricValue.mean(error.mul(error)); })
                .optimizer(new AdamW(.02, .5, .75, .2, .1))
                .parameterGroups(List.of(new ParameterGroup(List.of("layers/0/weight"), new Sgd(.125, .5, .01, 0, true)),
                        new ParameterGroup(List.of("layers/0/bias"), new Adam(.01, .5, .75, .2, .1))))
                .gradientAccumulation().lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64))
                .learningRate(LearningRateSchedule.warmupCosine(3, 12).minRatio(.2)).specializationLimit(1).compile()) {
            return session.artifact();
        }
    }

    private static Recording source(long seed, int ahead) throws IOException {
        return new Recording(BatchSources.bucketed(List.of(child(2, seed + 1, ahead), child(3, seed + 2, ahead)),
                true, seed));
    }
    private static LazyBatchSource child(int batchSize, long seed, int ahead) throws IOException {
        var dataset = Datasets.indexed(6, "global-bucket=" + batchSize, (index, context) -> List.of(
                HostValue.doubles(Shape.of(1), .5 + index * .125 + context.random(7).nextDouble(-.1, .1)),
                HostValue.doubles(Shape.of(1), 1 + index % 2)));
        var scalarFeature = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        return BatchSources.lazy(dataset).sampleDescriptors(List.of(scalarFeature, scalarFeature)).batchSize(batchSize)
                .lastBatch(LastBatch.REQUIRE_FULL).shuffle(seed).prefetch(ahead).build();
    }
    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE),
                actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
    }
    private static final class Recording implements BatchSource {
        private final BatchSource delegate;
        private TrainingBatch current;
        private final List<String> consumed = new ArrayList<>();
        Runnable onAdvance = () -> {};
        Recording(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return current = delegate.peek(); }
        @Override public void advance() {
            var signature = new StringBuilder();
            for (var value : current.inputs()) signature.append(value.descriptor()).append(Arrays.toString(value.toByteArray()));
            consumed.add(signature.toString()); delegate.advance(); current = null; onAdvance.run();
        }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public Runnable prepareRestore(BatchSourceState state) {
            var commit = delegate.prepareRestore(state);
            return () -> { commit.run(); current = null; };
        }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
