package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.data.*;
import io.github.pho001.synaptik.data.sampling.BatchSampler;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.data.sequence.*;
import io.github.pho001.synaptik.data.text.TextReaders;
import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.*;
import io.github.pho001.synaptik.execution.run.data.*;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class LazyPipelineRunnerTest {
    @TempDir Path directory;

    @Test @Timeout(45)
    void checkpointWithBlockedAheadWorkResumesSameNativeStateSamplesAndRngAsSynchronousLoading() throws Exception {
        List<Path> files = numbers("original");
        Thread owner = Thread.currentThread();
        Set<Thread> nativeThreads = ConcurrentHashMap.newKeySet();
        TraceContext trace = TraceContext.of(event -> {
            if (event.phase() == TracePhase.COMPILE || event.phase() == TracePhase.EXECUTE
                    || event.phase() == TracePhase.HOST_TO_DEVICE || event.phase() == TracePhase.DEVICE_TO_HOST) {
                nativeThreads.add(Thread.currentThread());
            }
        });
        var options = RunOptions.epochs(3).accumulationSteps(4)
                .monitor(ValidationMonitor.minimize("loss").minDelta(1e6).patience(3))
                .reduceOnPlateau(ReduceLROnPlateau.minimize("loss").minDelta(1e6).patience(1).factor(.5).minRate(.0025));
        ModelArtifact initial;
        RunCheckpoint expected;
        var synchronous = new ArrayList<String>();
        var synchronousValidation = new ArrayList<String>();
        try (var runtime = XlaBackend.open(trace);
             var train = new Recording(source(features(files), 31, false, 0));
             var validation = new Recording(source(features(files), 47, false, 0))) {
            initial = initial(runtime);
            try (var runner = TrainingRunner.create(runtime, initial, train, validation, options, new RunTrace())) {
                runner.run();
                expected = runner.checkpoint();
                synchronous.addAll(train.consumed);
                synchronousValidation.addAll(validation.consumed);
            }
        }
        var sampler = new BatchSampler(12, 2, LastBatch.REQUIRE_FULL, 31, true);
        sampler.restore(new BatchSampler.State(31, true, 1, 0));
        var gate = new Gate(sampler.sampleIndex(2, 0));
        var decodeCount = new AtomicInteger();
        Set<Thread> producerThreads = ConcurrentHashMap.newKeySet();
        var dataset = Datasets.files(files, "strict-number-text-v1", input -> {
            decodeCount.incrementAndGet();
            return TextReaders.read(input);
        }).map("noise=.125;target=1+index%2;v1", (text, context) -> {
            producerThreads.add(Thread.currentThread());
            gate.block(context);
            return row(text, context);
        });
        Path saved = directory.resolve("pending.synmodel");
        var consumedPrefix = new ArrayList<String>();
        var validationPrefix = new ArrayList<String>();
        try (var runtime = XlaBackend.open(trace);
             var train = new Recording(source(dataset, 31, false, 2));
             var validation = new Recording(source(features(files), 47, false, 2))) {
            assertEquals(0, decodeCount.get());
            train.inputSignatures();
            train.snapshot();
            assertEquals(0, decodeCount.get());
            try (var runner = TrainingRunner.create(runtime, initial, train, validation, options, new RunTrace())) {
                train.onPeek = () -> {
                    var cursor = train.snapshot();
                    if (cursor.epoch() == 1 && cursor.position() == 1) {
                        try { assertTrue(gate.started.await(10, TimeUnit.SECONDS)); }
                        catch (InterruptedException failure) { Thread.currentThread().interrupt(); throw new AssertionError(failure); }
                    }
                };
                train.onAdvance = () -> {
                    var cursor = train.snapshot();
                    if (cursor.epoch() == 1 && cursor.position() == 2) runner.requestStop();
                };
                try {
                    runner.run();
                    assertEquals(0, gate.started.getCount());
                    assertEquals(1, gate.release.getCount());
                    var checkpoint = runner.checkpoint(); // Must not wait for the blocked producer.
                    assertEquals(2, checkpoint.source().position());
                    assertEquals(new AccumulationState(2, 2), checkpoint.metrics().accumulation().orElseThrow());
                    RunFiles.save(saved, checkpoint);
                    consumedPrefix.addAll(train.consumed);
                    validationPrefix.addAll(validation.consumed);
                } finally {
                    gate.release.countDown();
                }
            }
        }
        assertFalse(producerThreads.isEmpty());
        assertFalse(producerThreads.contains(owner));
        List<Path> copied = numbers("copied");
        try (var runtime = XlaBackend.open(trace);
             var train = new Recording(source(features(copied), -999, true, 0));
             var validation = new Recording(source(features(copied), -777, true, 0));
             var runner = TrainingRunner.resume(runtime, RunFiles.load(saved), train, validation, new RunTrace())) {
            runner.run();
            var actual = runner.checkpoint();
            assertState(expected.model().state(), actual.model().state());
            assertEquals(expected.source(), actual.source());
            assertEquals(expected.validationSource(), actual.validationSource());
            assertEquals(expected.metrics().monitor(), actual.metrics().monitor());
            assertEquals(expected.metrics().plateau(), actual.metrics().plateau());
            assertEquals(expected.metrics().learningRate(), actual.metrics().learningRate());
            assertEquals(new AccumulationState(6, 0), actual.metrics().accumulation().orElseThrow());
            consumedPrefix.addAll(train.consumed);
            validationPrefix.addAll(validation.consumed);
            assertEquals(synchronous, consumedPrefix);
            assertEquals(synchronousValidation, validationPrefix);
        }
        assertEquals(Set.of(owner), nativeThreads);
    }

    @Test
    void separateFixedWidthBucketsCarryFullOptimizerHistoryInsteadOfTrainingIndependentModels() throws Exception {
        List<Path> files = new ArrayList<>();
        for (String text : List.of("a", "a b", "a b c", "c b a c")) {
            Path path = directory.resolve("sequence-" + files.size());
            Files.writeString(path, text);
            files.add(path);
        }
        var texts = Datasets.texts(files);
        var tokenizer = WhitespaceTokenizer.of(List.of("a", "b", "c"));
        StateSnapshot full = null;
        try (var runtime = XlaBackend.open()) {
            for (var bucket : LengthBuckets.partition(new int[]{1, 2, 3, 4}, 2, 4)) {
                int width = bucket.length();
                var padding = LongSequenceBatcher.builder().paddingValue(tokenizer.paddingId()).length(width)
                        .paddingSide(PaddingSide.RIGHT).axisOrder(SequenceAxisOrder.BATCH_MAJOR).build();
                var samples = texts.select(bucket.indices()).map("ids+mask+target;v1;width=" + width, (text, context) -> {
                    var padded = padding.batch(List.of(tokenizer.encode(text)));
                    return List.of(HostValue.longs(Shape.of(width), padded.tokens()),
                            HostValue.fromNestedArray(padded.validMask()), HostValue.doubles(Shape.of(1), 1));
                });
                var ids = new TensorDescriptor(DataType.INT64, Shape.of(2, width));
                var mask = new TensorDescriptor(DataType.BOOL, Shape.of(2, width));
                var base = Model.builder().input(DataType.INT64, 2, width).precision(PrecisionPolicy.FLOAT64)
                        .embedding(5, 1).build();
                var model = Model.define(PrecisionPolicy.FLOAT64, List.of(ids, mask), base.schema(), base.stateInputs(),
                        base.initialState(Map.of("layers/0/weight", HostValue.doubles(Shape.of(5, 1), 7, 5, 1, 1, 1)
                                .data().toArray(JAVA_BYTE))),
                        (inputs, state, mode) -> ForwardResult.of(state.get("layers/0/weight").embedding(inputs.get(0))
                                .sum(1, inputs.get(1).reshape(2, width, 1))));
                var builder = Execution.on(runtime).training(model)
                        .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                        .optimizer(new Sgd(.125, .5, 0)).gradientAccumulation()
                        .learningRate(LearningRateSchedule.constant());
                if (full != null) builder.resume(full);
                try (var source = BatchSources.lazy(samples).sampleDescriptors(List.of(
                        new TensorDescriptor(DataType.INT64, Shape.of(width)), new TensorDescriptor(DataType.BOOL, Shape.of(width)),
                        new TensorDescriptor(DataType.FLOAT64, Shape.of(1))))
                        .batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).prefetch(1).build();
                     var runner = TrainingRunner.create(builder.compile(), source, null, RunOptions.epochs(1))) {
                    runner.run();
                    full = runner.modelArtifact().state();
                    assertEquals(width == 2 ? 1 : 2, runner.snapshot().metrics().accumulation().orElseThrow().optimizerUpdates());
                }
            }
        }
        assertNotNull(full);
        assertArrayEquals(new double[]{7, 5, -.375, -.375, -.625}, HostValue.copyOf(
                full.schema().entry("layers/0/weight").descriptor(), full.data("layers/0/weight")).toDoubleArray());
    }

    @Test
    void lazilyDecodedImagesReachNativeForwardAndBackwardWithoutHiddenNormalization() throws Exception {
        var paths = new ArrayList<Path>();
        for (int scale : List.of(1, 2)) {
            var image = new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB);
            image.setRGB(0, 0, 0xff000000 | (16 * scale << 16) | (32 * scale << 8) | 64 * scale);
            Path path = directory.resolve("image-" + scale + ".png");
            assertTrue(ImageIO.write(image, "png", path.toFile()));
            image.flush();
            paths.add(path);
        }
        var samples = Datasets.images(paths).map("RGB-HWC-div256;target-zero;v1", (image, context) -> {
            int[] rgb = image.rgb();
            return List.of(HostValue.doubles(Shape.of(3), rgb[0] / 256.0, rgb[1] / 256.0, rgb[2] / 256.0),
                    HostValue.doubles(Shape.of(1), 0));
        });
        var model = Model.builder().input(DataType.FLOAT64, 2, 3).precision(PrecisionPolicy.FLOAT64).linear(1, false).build();
        try (var runtime = XlaBackend.open();
             var source = BatchSources.lazy(samples).sampleDescriptors(List.of(new TensorDescriptor(DataType.FLOAT64, Shape.of(3)),
                             new TensorDescriptor(DataType.FLOAT64, Shape.of(1))))
                     .batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).prefetch(1).build();
             var runner = TrainingRunner.create(Execution.on(runtime).training(model)
                     .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                     .initialState(model.initialState(Map.of("layers/0/weight", HostValue.doubles(Shape.of(3, 1), 1, 1, 1)
                             .data().toArray(JAVA_BYTE))))
                     .optimizer(new Sgd(.125)), source, null, RunOptions.epochs(1))) {
            runner.run();
            var state = runner.modelArtifact().state();
            assertArrayEquals(new double[]{.9658203125, .931640625, .86328125}, HostValue.copyOf(
                    state.schema().entry("layers/0/weight").descriptor(), state.data("layers/0/weight")).toDoubleArray());
        }
    }

    private List<Path> numbers(String name) throws IOException {
        Path root = Files.createDirectory(directory.resolve(name));
        var result = new ArrayList<Path>();
        for (int i = 0; i < 12; i++) {
            Path path = root.resolve(i + ".txt");
            Files.writeString(path, Integer.toString(i));
            result.add(path);
        }
        return result;
    }
    private static Dataset<List<HostValue>> features(List<Path> files) throws IOException {
        return Datasets.files(files, "strict-number-text-v1", TextReaders::read).map("noise=.125;target=1+index%2;v1", (text, context) -> {
            return row(text, context);
        });
    }
    private static List<HostValue> row(String text, SampleContext context) {
        double i = Double.parseDouble(text);
        double x = 2 + i * .25 + context.random(31).nextDouble(-.125, .125);
        return List.of(HostValue.doubles(Shape.of(1), x), HostValue.doubles(Shape.of(1), 1 + (int) i % 2));
    }
    private static LazyBatchSource source(Dataset<? extends List<HostValue>> dataset, long seed, boolean ordered, int ahead) throws IOException {
        var builder = BatchSources.lazy(dataset).sampleDescriptors(List.of(new TensorDescriptor(DataType.FLOAT64, Shape.of(1)),
                        new TensorDescriptor(DataType.FLOAT64, Shape.of(1))))
                .batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).prefetch(ahead).seed(seed);
        if (!ordered) builder.shuffle(seed);
        return builder.build();
    }
    private static ModelArtifact initial(DeviceRuntime runtime) {
        var model = Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64)
                .seed(17).linear(1).batchNorm(1, .25, 1).dropout(.25).build();
        try (var session = Execution.on(runtime).training(model)
                .objective(model.outputDescriptor(), (p, y) -> { var e = p.sub(y); return e.mul(e).sum(); })
                .metric("loss", (p, y) -> { var e = p.sub(y); return MetricValue.mean(e.mul(e)); })
                .optimizer(new AdamW(.02, .5, .75, .2, .1))
                .parameterGroups(List.of(new ParameterGroup(List.of("layers/0/weight"), new Sgd(.125, .5, .01, 0, true)),
                        new ParameterGroup(List.of("layers/0/bias"), new Adam(.01, .5, .75, .2, .1))))
                .gradientAccumulation().lossScaling(new LossScaling(8, 2, 2, .5f, 1, 64))
                .learningRate(LearningRateSchedule.warmupCosine(3, 12).minRatio(.2)).compile()) {
            return session.artifact();
        }
    }
    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE),
                actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
    }
    private static final class Gate {
        final int index;
        final CountDownLatch started = new CountDownLatch(1), release = new CountDownLatch(1);
        Gate(int index) { this.index = index; }
        void block(SampleContext context) throws IOException {
            if (context.epoch() == 1 && context.index() == index) {
                started.countDown();
                try { release.await(); }
                catch (InterruptedException failure) { Thread.currentThread().interrupt(); throw new InterruptedIOException("Cancelled test decode"); }
            }
        }
    }
    private static final class Recording implements BatchSource {
        private final BatchSource delegate;
        private TrainingBatch current;
        private final List<String> consumed = new ArrayList<>();
        Runnable onPeek = () -> {}, onAdvance = () -> {};
        Recording(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { current = delegate.peek(); onPeek.run(); return current; }
        @Override public void advance() {
            try {
                MessageDigest digest = MessageDigest.getInstance("SHA-256");
                for (var value : current.inputs()) digest.update(value.data().asByteBuffer());
                consumed.add(HexFormat.of().formatHex(digest.digest()));
            } catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
            delegate.advance();
            current = null;
            onAdvance.run();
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
