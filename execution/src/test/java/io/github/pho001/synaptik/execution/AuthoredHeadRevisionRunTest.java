package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.MetricProgress;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunMetrics;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.RunStage;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import java.util.Set;
import java.util.UUID;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class AuthoredHeadRevisionRunTest {
    private static final Shape DATA = Shape.of(2, 8, 128);
    private static final Shape INDICES = Shape.of(3);
    private static final long[] IDS = {6, 1, 6};
    private static final long MODEL_SEED = 42;
    private static final long HEAD_SEED = 713;
    private static final Sgd SGD = new Sgd(.05, .5, 0);
    private static final RunOptions OPTIONS = RunOptions.epochs(1);
    private static final String STEP = LearningRateState.stepState(SGD);
    private static final List<String> ENCODER = List.of("encoder/bias", "encoder/weight");
    private static final List<String> HEAD = List.of("head/bias", "head/weight");
    private static final List<String> PARAMETERS = List.of("encoder/bias", "encoder/weight", "head/bias", "head/weight");

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void renameResumesExactlyButNewHeadStartsANewRun(String backend, @TempDir Path temp) throws Exception {
        try (var runtime = openCpu(backend)) {
            var execution = Execution.on(runtime);
            var original = model(10, MODEL_SEED);
            var initial = prepare(original, true);
            var originalBatches = batches(10);
            var probeData = data(3);
            var probe = inputs(probeData);
            var trainedPath = temp.resolve("trained.synmodel");
            var modelOnlyPath = temp.resolve("model-only.synmodel");

            // B1: take raw reference values directly from the runner before either export.
            RunCheckpoint first;
            try (var source = new FixedBatches(originalBatches);
                 var runner = TrainingRunner.create(runtime, initial, source, null, OPTIONS, new RunTrace())) {
                source.afterAdvance = runner::requestStop;
                runner.run();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                first = runner.checkpoint();
                assertEquals(1, first.source().position());
                assertEquals(1, first.progress().completedBatches());
                assertEquals(1, first.metrics().training().observedBatches());
                assertEquals(1, first.metrics().accumulation().orElseThrow().optimizerUpdates());
                assertEquals(1, step(first.model().state()));
                for (String name : PARAMETERS) {
                    assertNotEquals(-1L, initial.state().data(name).mismatch(first.model().state().data(name)), name);
                    String momentum = momentum(name);
                    assertNotEquals(-1L, initial.state().data(momentum).mismatch(first.model().state().data(momentum)), momentum);
                }
                RunFiles.save(trainedPath, first);
                Artifacts.save(modelOnlyPath, runner.modelArtifact());
            }
            var trainedState = first.model().state();
            var trained = Artifacts.load(trainedPath);
            var modelOnly = Artifacts.load(modelOnlyPath);
            assertTrue(RunFiles.decode(modelOnly).isEmpty());
            var noRun = assertThrows(IOException.class, () -> RunFiles.load(modelOnlyPath));
            assertTrue(noRun.getMessage().contains("no run continuation"), noRun::getMessage);
            assertEquals(first.model().program(), modelOnly.program());
            assertSnapshot(trainedState, modelOnly.state());
            assertSnapshot(trainedState, trained.state());
            var reopenedBoundary = RunFiles.load(trainedPath);
            assertSavedBoundary(first, reopenedBoundary);
            assertEquals(1, reopenedBoundary.progress().completedBatches());
            assertEquals(2, reopenedBoundary.progress().completedExamples());
            assertTrue(reopenedBoundary.progress().lastLoss().isPresent());
            assertEquals(1, reopenedBoundary.metrics().training().observedBatches());
            var trainedRevision = ModelRevision.open(trained);
            var modelOnlyRevision = ModelRevision.open(modelOnly);
            assertEquals(source(trainedRevision), source(modelOnlyRevision));
            var modelOnlySource = source(modelOnlyRevision);
            assertEquals(owner(source(trainedRevision), "encoder"), owner(modelOnlySource, "encoder"));
            assertEquals(owner(source(trainedRevision), "head"), owner(modelOnlySource, "head"));
            var copiedPath = temp.resolve("unchanged.synmodel");
            Artifacts.save(copiedPath, trainedRevision.build(true).artifact());
            assertEquals(Artifacts.versionToken(trainedPath), Artifacts.versionToken(copiedPath));
            assertSavedBoundary(first, RunFiles.load(copiedPath));

            var before = source(trainedRevision);
            assertEquals(original.source().orElseThrow().structure(), before.structure());
            assertEquals(original.source().orElseThrow().stateSlots(), before.stateSlots());
            var encoderId = id(use(before, "encoder"));
            var headId = id(use(before, "head"));
            var encoderOwner = owner(before, "encoder");
            var headOwner = owner(before, "head");
            assertNotEquals(encoderOwner, headOwner);
            assertConnections(before, "encoder");
            var originalPrediction = prediction(execution, first.model(), probe);
            assertPredictionBits(originalPrediction, prediction(execution, trained, probe), 10);

            // B2: rename only the presentation label and reopen the saved continuation.
            var renamedPath = temp.resolve("renamed.synmodel");
            var rename = trainedRevision.withUseName(encoderId, "backbone").build(true);
            assertEquals(PARAMETERS, names(rename.retained()));
            assertTrue(rename.initialized().isEmpty());
            Artifacts.save(renamedPath, rename.artifact());
            var renamed = Artifacts.load(renamedPath);
            var renamedRevision = ModelRevision.open(renamed);
            var afterRename = source(renamedRevision);
            assertEquals(encoderId, id(use(afterRename, "backbone")));
            assertEquals(encoderOwner, owner(afterRename, "encoder"));
            assertEquals(headId, id(use(afterRename, "head")));
            assertEquals(before.stateSlots(), afterRename.stateSlots());
            assertEquals(before.computation(), afterRename.computation());
            assertConnections(afterRename, "backbone");
            assertSavedBoundary(first, RunFiles.load(renamedPath));
            assertPredictionBits(originalPrediction, prediction(execution, renamed, probe), 10);

            RunCheckpoint uninterrupted;
            try (var source = new FixedBatches(originalBatches);
                 var runner = TrainingRunner.create(runtime, initial, source, null, OPTIONS, new RunTrace())) {
                runner.run();
                assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
                uninterrupted = runner.checkpoint();
            }
            assertEquals(2, uninterrupted.source().position());
            assertEquals(2, step(uninterrupted.model().state()));
            assertContinues(runtime, renamedPath, originalBatches, uninterrupted);

            var coldPolicyPath = temp.resolve("changed-cold-policy.synmodel");
            var coldPolicy = new InitializationSettings(OptionalLong.of(73), Optional.of(InitializationRecipe.constant(.75)), Optional.empty());
            var configured = trainedRevision.withInitializationSettings(coldPolicy).build(true);
            Artifacts.save(coldPolicyPath, configured.artifact());
            var configuredFile = RunFiles.load(coldPolicyPath);
            assertSavedBoundary(first, configuredFile);
            assertEquals(coldPolicy, ModelRevision.open(configuredFile.model()).initializationSettings());
            assertContinues(runtime, coldPolicyPath, originalBatches, uninterrupted);

            // B3: replace the old head on the same Gather output and save the derived model.
            var replacement = renamedRevision.withLinearHead(headId, 3, HEAD_SEED).build(true);
            assertEquals(ENCODER, names(replacement.retained()));
            assertEquals(HEAD, names(replacement.initialized()));
            var threeClassPath = temp.resolve("three-classes.synmodel");
            Artifacts.save(threeClassPath, replacement.artifact());
            var threeClass = Artifacts.load(threeClassPath);
            assertTrue(threeClass.program().training().isEmpty());
            assertTrue(threeClass.runSection().isEmpty());
            var threeClassRevision = ModelRevision.open(threeClass);
            var afterReplacement = source(threeClassRevision);
            assertEquals(encoderId, id(use(afterReplacement, "backbone")));
            assertEquals(encoderOwner, owner(afterReplacement, "encoder"));
            assertEquals(before.stateSlots().get("encoder/weight"), afterReplacement.stateSlots().get("encoder/weight"));
            assertEquals(before.stateSlots().get("encoder/bias"), afterReplacement.stateSlots().get("encoder/bias"));
            assertEquals(use(before, "activation").useId(), use(afterReplacement, "activation").useId());
            assertEquals(use(before, "selected").useId(), use(afterReplacement, "selected").useId());
            assertNotEquals(headId, id(use(afterReplacement, "head")));
            var replacementOwner = owner(afterReplacement, "head");
            assertNotEquals(headOwner, replacementOwner);
            assertNotEquals(encoderOwner, replacementOwner);
            assertConnections(afterReplacement, "backbone");

            var independentModel = model(3, HEAD_SEED);
            var independentWeights = independentModel.initialState();
            var reopened = threeClassRevision.build(true);
            for (var state : List.of(replacement.artifact().state(), threeClass.state(), reopened.artifact().state())) {
                for (String name : ENCODER) assertSlot(trainedState, state, name);
                for (String name : HEAD) assertSlot(independentWeights, state, name);
            }
            var revisedPrediction = prediction(execution, threeClass, probe);
            assertEquals(Shape.of(2, 3, 3), revisedPrediction.descriptor().shape());
            assertArrayEquals(reference(probeData, trainedState, independentWeights), revisedPrediction.toFloatArray(), 1e-5f);

            // Same path, dtype and extent are not identity, even when replacing a saved resumable head.
            var sameWidth = ModelRevision.open(Artifacts.load(renamedPath)).withLinearHead(headId, 10, HEAD_SEED).build(true);
            assertEquals(ENCODER, names(sameWidth.retained()));
            assertEquals(HEAD, names(sameWidth.initialized()));
            var sameWidthPath = temp.resolve("ten-new-classes.synmodel");
            Artifacts.save(sameWidthPath, sameWidth.artifact());
            var reopenedSameWidth = Artifacts.load(sameWidthPath);
            assertEquals(original.schema(), reopenedSameWidth.state().schema());
            assertNotEquals(headOwner, owner(reopenedSameWidth.program().source().orElseThrow(), "head"));
            assertTrue(reopenedSameWidth.program().training().isEmpty());
            assertTrue(reopenedSameWidth.runSection().isEmpty());
            for (String name : ENCODER) assertSlot(trainedState, reopenedSameWidth.state(), name);
            var independentTen = model(10, HEAD_SEED).initialState();
            for (String name : HEAD) {
                assertSlot(independentTen, reopenedSameWidth.state(), name);
                assertNotEquals(-1L, trainedState.data(name).mismatch(reopenedSameWidth.state().data(name)), name);
            }

            // Even when every byte survives, the replacement has a new use identity, not a new display name.
            var allRetained = ModelRevision.open(Artifacts.load(renamedPath))
                    .withLinearHead(headId, 10, HEAD_SEED, Set.of("weight", "bias")).build(true);
            var allRetainedPath = temp.resolve("ten-retained-classes.synmodel");
            Artifacts.save(allRetainedPath, allRetained.artifact());
            var reopenedRetained = Artifacts.load(allRetainedPath);
            assertEquals(PARAMETERS, names(allRetained.retained()));
            assertTrue(allRetained.initialized().isEmpty());
            assertTrue(reopenedRetained.program().training().isEmpty());
            assertTrue(reopenedRetained.runSection().isEmpty());
            for (String name : PARAMETERS) assertSlot(trainedState, reopenedRetained.state(), name);

            // B4: a new target and optimizer are chosen explicitly; the original file still resumes.
            var refusal = assertThrows(IOException.class, () -> RunFiles.load(threeClassPath));
            assertTrue(refusal.getMessage().contains("no run continuation"), refusal::getMessage);
            var fresh = reopened.prepareTraining(0, independentModel.outputDescriptor(),
                    AuthoredHeadRevisionRunTest::squaredError, SGD);
            var independentTraining = prepare(independentModel, false).state();
            try (var source = new FixedBatches(batches(3));
                 var runner = TrainingRunner.create(runtime, fresh, source, null, OPTIONS, new RunTrace())) {
                var start = runner.checkpoint();
                assertEquals(0, start.source().epoch());
                assertEquals(0, start.source().position());
                assertEquals(new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0), start.progress());
                assertEquals(new RunMetrics(RunStage.TRAINING, MetricProgress.empty(List.of("loss")),
                        Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                        Optional.empty(), List.of()), start.metrics());
                assertEquals(0, step(start.model().state()));
                for (String name : PARAMETERS) {
                    assertSlot(threeClass.state(), start.model().state(), name);
                    assertSlot(independentTraining, start.model().state(), momentum(name));
                }
                source.afterAdvance = runner::requestStop;
                runner.run();
                var updated = runner.checkpoint();
                assertEquals(1, updated.source().position());
                assertEquals(1, step(updated.model().state()));
            }
            assertSavedBoundary(first, RunFiles.load(trainedPath));
            assertPredictionBits(originalPrediction, prediction(execution, Artifacts.load(trainedPath), probe), 10);
            assertContinues(runtime, trainedPath, originalBatches, uninterrupted);
        }
    }

    private static DeviceRuntime openCpu(String backend) {
        assumeTrue(Runtimes.catalog().stream().anyMatch(provider -> provider.id().equals(backend)), backend + " is not installed");
        try {
            return Runtimes.open(RuntimeConfiguration.cpu(backend));
        } catch (UnsupportedOperationException | IllegalStateException | LinkageError failure) {
            String message = String.valueOf(failure.getMessage());
            boolean missing = backend.equals("iree")
                    ? message.startsWith("No pinned IREE package") || message.startsWith("Missing bundled IREE resource")
                        || message.startsWith("Packaged IREE does not support driver")
                    : message.startsWith("The fixed XLA CPU distribution does not support")
                        || failure.getCause() instanceof IOException cause
                        && String.valueOf(cause.getMessage()).startsWith("Missing mandatory XLA resource");
            assumeTrue(!missing, message);
            throw failure;
        }
    }

    private static Model model(int classes, long seed) {
        return Model.builder().input(DataType.FLOAT32, 2, 8, 128)
                .input("ids", new TensorDescriptor(DataType.INT64, INDICES)).seed(seed)
                .named("encoder").linear(64).named("activation").gelu()
                .named("selected").gather("ids", 1).named("head").linear(classes).build();
    }

    private static ModelArtifact prepare(Model model, boolean accumulation) {
        var objective = new ModelPreparation.Objective(0, model.outputDescriptor(), (p, y) -> squaredError(p, y).mean(),
                Map.of("loss", (p, y) -> MetricValue.mean(squaredError(p, y))));
        return ModelPreparation.training(model, model.initialState(), objective, Optional.empty(), SGD, accumulation, Optional.empty());
    }

    private static Tensor squaredError(Tensor prediction, Tensor target) {
        var error = prediction.sub(target);
        return error.mul(error);
    }

    private static float[] data(int sample) {
        var data = new float[Math.toIntExact(DATA.elementCount())];
        for (int i = 0; i < data.length; i++) data[i] = ((i * 43 + sample * 31) % 181 - 90) / 160f;
        return data;
    }

    private static List<HostValue> inputs(float[] data) {
        return List.of(HostValue.floats(DATA, data), HostValue.longs(INDICES, IDS));
    }

    private static List<TrainingBatch> batches(int classes) {
        return List.of(batch(classes, 1), batch(classes, 2));
    }

    private static TrainingBatch batch(int classes, int sample) {
        var input = inputs(data(sample));
        var target = new float[2 * 3 * classes];
        for (int i = 0; i < target.length; i++) target[i] = ((i * 29 + sample * 17) % 101 - 40) / 50f;
        return new TrainingBatch(List.of(input.get(0), input.get(1), HostValue.floats(Shape.of(2, 3, classes), target)), 2);
    }

    private static void assertContinues(DeviceRuntime runtime, Path path, List<TrainingBatch> batches,
                                        RunCheckpoint uninterrupted) throws Exception {
        var checkpoint = RunFiles.load(path);
        try (var source = new FixedBatches(batches);
             var runner = TrainingRunner.resume(runtime, checkpoint, source, null, new RunTrace())) {
            assertEquals(checkpoint.source(), source.snapshot());
            assertSame(batches.get(1), source.peek(), "resume must start at the next unacknowledged batch");
            runner.run();
            assertEquals(RunPhase.COMPLETED, runner.snapshot().phase());
            var continued = runner.checkpoint();
            assertSnapshot(uninterrupted.model().state(), continued.model().state());
            assertEquals(uninterrupted.source(), continued.source());
            assertEquals(uninterrupted.metrics(), continued.metrics());
            var expected = uninterrupted.progress();
            var actual = continued.progress();
            assertEquals(expected.completedBatches(), actual.completedBatches());
            assertEquals(expected.completedExamples(), actual.completedExamples());
            assertEquals(expected.lastLoss(), actual.lastLoss());
            assertEquals(expected.epochLossSum(), actual.epochLossSum());
            assertEquals(expected.epochLossCount(), actual.epochLossCount());
        }
    }

    private static void assertSavedBoundary(RunCheckpoint expected, RunCheckpoint actual) {
        assertSnapshot(expected.model().state(), actual.model().state());
        assertEquals(expected.model().program().training(), actual.model().program().training());
        assertEquals(expected.options(), actual.options());
        assertEquals(expected.source(), actual.source());
        assertEquals(expected.progress(), actual.progress());
        assertEquals(expected.metrics(), actual.metrics());
    }

    private static Model.Source source(ModelRevision revision) { return revision.authoredSource().orElseThrow(); }

    private static ModelStructure use(Model.Source source, String label) {
        return source.structure().children().stream().filter(child -> child.layer().name().equals(label)).findFirst().orElseThrow();
    }

    private static UUID id(ModelStructure use) { return use.useId().orElseThrow(); }

    private static UUID owner(Model.Source source, String path) {
        var weight = source.stateSlots().get(path + "/weight");
        var bias = source.stateSlots().get(path + "/bias");
        assertEquals("weight", weight.localName());
        assertEquals("bias", bias.localName());
        assertEquals(weight.ownerId(), bias.ownerId());
        return weight.ownerId();
    }

    private static void assertConnections(Model.Source source, String encoderLabel) {
        var encoder = use(source, encoderLabel);
        var gelu = use(source, "activation");
        var gather = use(source, "selected");
        var head = use(source, "head");
        var ports = new AuthoredPorts(source.graph());
        var data = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        var indices = source.graph().inputs().get(source.inputs().get(1).graphInputIndex());
        assertEquals("ids", source.inputs().get(1).name());
        assertEquals(List.of(data), ports.inputs(encoder));
        assertEquals(List.of(encoder.anchor().orElseThrow().result()), ports.inputs(gelu));
        assertEquals(List.of(gelu.anchor().orElseThrow().result(), indices), ports.inputs(gather));
        assertEquals(List.of(gather.anchor().orElseThrow().result()), ports.inputs(head));
        assertEquals(List.of(head.anchor().orElseThrow().result()), source.computation().graph().forwardOutputs());
        assertEquals(List.of(new ModelStructure.StateUse("weight", "encoder/weight"),
                new ModelStructure.StateUse("bias", "encoder/bias")), encoder.stateUses());
        assertEquals(List.of(new ModelStructure.StateUse("weight", "head/weight"),
                new ModelStructure.StateUse("bias", "head/bias")), head.stateUses());
    }

    private static String momentum(String parameter) { return "optimizer/sgd/momentum/" + parameter; }

    private static long step(StateSnapshot state) { return state.data(STEP).get(ValueLayout.JAVA_LONG_UNALIGNED, 0); }

    private static List<String> names(List<StateEntry> entries) { return entries.stream().map(StateEntry::name).sorted().toList(); }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertSlot(expected, actual, entry.name());
    }

    private static void assertSlot(StateSnapshot expected, StateSnapshot actual, String name) {
        assertEquals(expected.schema().entry(name), actual.schema().entry(name), name);
        assertEquals(-1L, expected.data(name).mismatch(actual.data(name)), name);
    }

    private static HostValue prediction(Execution execution, ModelArtifact artifact, List<HostValue> inputs) {
        try (var session = execution.load(artifact).compileInference()) {
            return session.run(inputs).getFirst();
        }
    }

    private static void assertPredictionBits(HostValue expected, HostValue actual, int classes) {
        assertEquals(Shape.of(2, 3, classes), actual.descriptor().shape());
        assertEquals(expected.descriptor(), actual.descriptor());
        assertEquals(-1L, expected.data().mismatch(actual.data()));
    }

    private static float[] lanes(StateSnapshot state, String name) {
        return HostValue.copyOf(state.schema().entry(name).descriptor(), state.data(name)).toFloatArray();
    }

    private static float[] reference(float[] data, StateSnapshot trained, StateSnapshot fresh) {
        var encoderWeight = lanes(trained, "encoder/weight");
        var encoderBias = lanes(trained, "encoder/bias");
        var headWeight = lanes(fresh, "head/weight");
        var headBias = lanes(fresh, "head/bias");
        var result = new float[2 * 3 * 3];
        var hidden = new double[64];
        int out = 0;
        for (int batch = 0; batch < 2; batch++) {
            for (long index : IDS) {
                int row = (batch * 8 + (int) index) * 128;
                for (int h = 0; h < 64; h++) {
                    double sum = encoderBias[h];
                    for (int i = 0; i < 128; i++) sum += (double) data[row + i] * encoderWeight[h * 128 + i];
                    hidden[h] = gelu(sum);
                }
                for (int c = 0; c < 3; c++) {
                    double sum = headBias[c];
                    for (int h = 0; h < 64; h++) sum += hidden[h] * headWeight[c * 64 + h];
                    result[out++] = (float) sum;
                }
            }
        }
        return result;
    }

    private static double gelu(double x) {
        // erf(x / sqrt(2)) via its convergent power series, independent of tensor/backend operations.
        double z = x / Math.sqrt(2);
        double term = z, sum = z;
        for (int n = 1; n <= 24; n++) {
            term *= -z * z / n;
            sum += term / (2 * n + 1);
        }
        return .5 * x * (1 + 2 * sum / Math.sqrt(Math.PI));
    }

    private static final class FixedBatches implements BatchSource {
        private final List<TrainingBatch> batches;
        private final String identity;
        private long epoch;
        private int position;
        private Runnable afterAdvance = () -> {};

        private FixedBatches(List<TrainingBatch> batches) {
            this.batches = batches;
            identity = "head-revision/" + batches.getFirst().inputs().getLast().descriptor().shape();
        }

        @Override public List<List<TensorDescriptor>> inputSignatures() {
            return List.of(batches.getFirst().inputs().stream().map(HostValue::descriptor).toList());
        }
        @Override public long batchesPerEpoch() { return batches.size(); }
        @Override public long examplesPerEpoch() { return batches.stream().mapToLong(TrainingBatch::examples).sum(); }
        @Override public TrainingBatch peek() { return position == batches.size() ? null : batches.get(position); }
        @Override public void advance() { position++; afterAdvance.run(); }
        @Override public void nextEpoch() { epoch++; position = 0; }
        @Override public BatchSourceState snapshot() {
            return new BatchSourceState("fixed-test-batches", identity, epoch, position, new byte[0]);
        }
        @Override public Runnable prepareRestore(BatchSourceState state) {
            if (!state.kind().equals("fixed-test-batches") || !state.identity().equals(identity)
                    || state.position() > batches.size() || state.payload().length != 0) {
                throw new IllegalArgumentException("Not a cursor for these fixed batches");
            }
            return () -> { epoch = state.epoch(); position = Math.toIntExact(state.position()); };
        }
        @Override public void close() {}
    }
}
