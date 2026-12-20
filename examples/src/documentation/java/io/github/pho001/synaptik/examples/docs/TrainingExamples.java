package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.artifact.ArtifactPaths;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.*;
import io.github.pho001.synaptik.execution.profiling.RuntimeOptimization;
import io.github.pho001.synaptik.execution.profiling.RuntimeTransition;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.EmbeddingWeights;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceStatistics;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;

/** Shared, deterministic consumer examples; native examples require an installed XLA CPU runtime. */
public final class TrainingExamples {
    private TrainingExamples() {}

    public static Model model() {
        // @start region="scalarModel"
        var scalar = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var batch = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor weight = Tensor.input(scalar);
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, scalar)));
        var initial = StateSnapshot.copyOf(schema, Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(batch), schema,
                Map.of("model/weight", weight), initial,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        // Before execution: scalar F64 weight = 2; input/output descriptors are F64[1].
        // A forward builds y = w*x symbolically; it does not change weight or allocate device values.
        // @end region="scalarModel"
        return model;
    }

    public static void hostValues() throws java.io.IOException {
        // @start region="hostValues"
        HostValue matrix = HostValue.fromNestedArray(new double[][]{{1, 2}, {3, 4}});
        HostValue grid = HostValue.range(DataType.INT64, 0L, 6L, 2L);
        HostValue stacked = HostValue.stack(List.of(
                HostValue.floats(Shape.of(2), 1, 2), HostValue.floats(Shape.of(2), 3, 4)));
        HostValue converted = HostValue.fromNestedArray(DataType.FLOAT64, new int[]{1, 2});
        HostValue fractionalGrid = HostValue.range(DataType.FLOAT64, 0.0, 1.0, .25);
        HostValue signedInts = HostValue.ints(Shape.of(2), -1, 2);
        HostValue signedLongs = HostValue.longs(Shape.of(2), -3, 4);
        HostValue doubles = HostValue.doubles(Shape.of(2), 1, 2);
        var descriptor = doubles.descriptor();
        byte[] bytes = doubles.toByteArray(); // Exact native-order F64 lane encoding.
        HostValue arrayCopy = HostValue.copyOf(descriptor, bytes);
        HostValue segmentCopy = HostValue.copyOf(descriptor, MemorySegment.ofArray(bytes));
        HostValue streamCopy = HostValue.readFrom(descriptor, new java.io.ByteArrayInputStream(bytes),
                java.nio.ByteOrder.nativeOrder());
        HostValue cachedStack = HostValue.stack(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 2)),
                List.of(arrayCopy, segmentCopy));
        // Both exact byte imports and the stream import remain F64[2] [1,2].
        // Explicit conversion is F64[2] [1,2]; fractional grid is F64[4] [0,.25,.5,.75].
        // Cached stack is F64[2,2] [[1,2],[1,2]]; no source arrays/streams/arenas are retained.
        if (converted.toDoubleArray()[1] != 2 || fractionalGrid.toDoubleArray()[3] != .75
                || signedInts.toIntArray()[0] != -1 || signedLongs.toLongArray()[0] != -3
                || streamCopy.toDoubleArray()[1] != 2 || cachedStack.toDoubleArray()[3] != 2
                || arrayCopy.data().get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 1)
            throw new AssertionError("Host import overloads");
        // Detached values: matrix F64[2,2] = [[1,2],[3,4]], grid I64[3] = [0,2,4],
        // stacked F32[2,2] = [[1,2],[3,4]]. No runtime has been opened.
        // @end region="hostValues"
        if (matrix.toDoubleArray()[3] != 4 || grid.toLongArray()[2] != 4
                || stacked.toFloatArray()[2] != 3) throw new AssertionError("Host import/collation");
    }

    public static void trainingAndResume() throws Exception {
        // @start region="trainingAndResume"
        var weightDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var inputDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor declaredWeight = Tensor.input(weightDescriptor);
        var modelSchema = new StateSchema(List.of(
                new StateEntry("model/weight", StateRole.PARAMETER, weightDescriptor)));
        var initialValues = StateSnapshot.copyOf(modelSchema,
                Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(inputDescriptor), modelSchema,
                Map.of("model/weight", declaredWeight), initialValues,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        // Before: scalar F64 weight = 2; model input/output F64[1].
        var batch = List.of(HostValue.doubles(Shape.of(1), 1), HostValue.doubles(Shape.of(1), 0));
        Path saved = Files.createTempFile("synaptik-doc-training-", ".synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            // Require an editable base rate with initial value at least .125; no accumulation or evaluation is required.
            var requirements = new TrainingBuilder.CompileRequirements(false, OptionalDouble.of(.125), Optional.empty(), true);
            try (var session = Execution.on(runtime).training(model)
                    .objective(model.outputDescriptors().getFirst(), (prediction, target) -> {
                        Tensor error = prediction.sub(target);
                        return error.mul(error).sum();
                    }).optimizer(new Sgd(0.125)).compile(requirements)) {
                double loss = session.run(batch).toDoubleArray()[0];
                // Pre-update loss = (2*1-0)^2 = 4; gradient = 4; next weight = 2 - .125*4 = 1.5.
                if (loss != 4 || session.learningRateState().updates() != 1) throw new AssertionError("First step");
                session.save(saved); // Full program, weight 1.5, SGD count 1, base/factor are saved.
                var stored = Artifacts.load(saved);
                if (!Artifacts.hasHeader(saved) || RunFiles.decode(stored).isPresent())
                    throw new AssertionError("Public model detection");
                try (var resumed = Execution.on(runtime).load(stored).compileTraining()) {
                    if (resumed.learningRateState().updates() != 1) throw new AssertionError("Resume count");
                    double nextLoss = resumed.run(batch).toDoubleArray()[0];
                    // Loss = 2.25; next weight = 1.125, accepted optimizer count = 2.
                    if (nextLoss != 2.25 || resumed.learningRateState().updates() != 2)
                        throw new AssertionError("Resumed step");
                    double actualWeight = resumed.readState("model/weight", 0, 1).values().toDoubleArray()[0];
                    if (actualWeight != 1.125) throw new AssertionError("Resumed weight");
                    session.run(batch);
                    for (var entry : session.schema().entries()) {
                        if (session.snapshot().data(entry.name()).mismatch(resumed.snapshot().data(entry.name())) != -1)
                            throw new AssertionError("Resume state differs: " + entry.name());
                    }
                }
            }
        } finally { Files.deleteIfExists(saved); }
        // @end region="trainingAndResume"
    }

    public static void accumulation() {
        // @start region="accumulation"
        var weightDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var inputDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor declaredWeight = Tensor.input(weightDescriptor);
        var modelSchema = new StateSchema(List.of(
                new StateEntry("model/weight", StateRole.PARAMETER, weightDescriptor)));
        var initialValues = StateSnapshot.copyOf(modelSchema,
                Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(inputDescriptor), modelSchema,
                Map.of("model/weight", declaredWeight), initialValues,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        // Before: scalar F64 weight = 2; model input/output F64[1].
        var batch = List.of(HostValue.doubles(Shape.of(1), 1), HostValue.doubles(Shape.of(1), 0));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).training(model)
                     .objective(model.outputDescriptors().getFirst(), (p, t) -> p.sub(t).mul(p.sub(t)).sum())
                     .optimizer(new Sgd(.125)).gradientAccumulation().compile()) {
            session.run(batch, GradientMode.ACCUMULATE); // pending SUM gradient = 4, weight still 2.
            if (session.accumulationState().pendingBatches() != 1) throw new AssertionError("Pending batch");
            session.run(batch, GradientMode.ACCUMULATE_AND_STEP); // SUM = 8, weight = 1, pending = 0.
            if (session.readState("model/weight", 0, 1).values().toDoubleArray()[0] != 1
                    || session.accumulationState().optimizerUpdates() != 1
                    || session.accumulationState().pendingBatches() != 0) throw new AssertionError("SUM update");
            session.zeroGrad(); // State-only clear; no forward/RNG update and no optimizer update.
            session.run(batch, GradientMode.ACCUMULATE); // w=1: pending gradient 2, still no update.
            session.run(batch, GradientMode.RESET_AND_STEP); // Discard old sum; apply current gradient 2 only.
            // w: 1 -> .75, accepted update count: 1 -> 2, pending batches -> 0.
            if (session.readState("model/weight", 0, 1).values().toDoubleArray()[0] != .75
                    || session.accumulationState().optimizerUpdates() != 2
                    || session.accumulationState().pendingBatches() != 0
                    || GradientMode.RESET_AND_STEP.runtimeId() != 0
                    || GradientMode.ACCUMULATE.runtimeId() != 1
                    || GradientMode.ACCUMULATE_AND_STEP.runtimeId() != 2)
                throw new AssertionError("Reset discards pending sums");
        }
        // @end region="accumulation"
    }

    public static void runner() throws Exception {
        // @start region="runner"
        var weightDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var inputDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor declaredWeight = Tensor.input(weightDescriptor);
        var modelSchema = new StateSchema(List.of(
                new StateEntry("model/weight", StateRole.PARAMETER, weightDescriptor)));
        var initialValues = StateSnapshot.copyOf(modelSchema,
                Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(inputDescriptor), modelSchema,
                Map.of("model/weight", declaredWeight), initialValues,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        // Before: scalar F64 weight = 2; model input/output F64[1].
        var sample = List.of(HostValue.doubles(Shape.scalar(), 1), HostValue.doubles(Shape.scalar(), 0));
        var dataset = Datasets.memory(List.of(sample)); // MemoryDataset has no close lifecycle.
        var options = RunOptions.epochs(2)
                .monitor(ValidationMonitor.minimize("loss").patience(3))
                .reduceOnPlateau(ReduceLROnPlateau.minimize("loss").patience(1));
        try (var batches = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).ordered().build();
             var validation = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).ordered().build();
             var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var runner = TrainingRunner.create(Execution.on(runtime).training(model)
                     .objective(model.outputDescriptors().getFirst(), (p, t) -> p.sub(t).mul(p.sub(t)).sum())
                     .metric("loss", (p, t) -> MetricValue.mean(p.sub(t).mul(p.sub(t))))
                     .optimizer(new Sgd(.125)), batches, validation, options)) {
            runner.run(); // Synchronous owner loop: weight 2 -> 1.5 -> 1.125; losses 4, 2.25.
            RunSnapshot snapshot = runner.snapshot(); // Detached; no implicit full-state readback.
            if (snapshot.phase() != RunPhase.COMPLETED || snapshot.progress().completedBatches() != 2
                    || snapshot.progress().completedExamples() != 2
                    || snapshot.progress().lastLoss().orElseThrow() != 2.25) throw new AssertionError("Run progress");
            double weight = runner.modelArtifact().state().data("model/weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0);
            if (weight != 1.125) throw new AssertionError("Runner weight");
            double validationLoss = snapshot.metrics().lastEpoch().orElseThrow().validation().orElseThrow()
                    .totals().getFirst().value().orElseThrow();
            // Validation reads current weights: 1.125^2 = 1.265625; both epochs improved.
            if (validationLoss != 1.265625 || snapshot.metrics().monitor().orElseThrow()
                    .bestEpoch().orElseThrow() != 1 || snapshot.metrics().plateau().orElseThrow().reductions() != 0)
                throw new AssertionError("Validation and independent controllers");
            Path savedRun = Files.createTempFile("synaptik-doc-run-", ".synmodel");
            try {
                var limits = RunCheckpointLimits.defaults();
                var boundedLimits = new RunCheckpointLimits(limits.maxFileBytes(), limits.maxStringBytes(),
                        limits.maxSourceStateBytes(), limits.artifactLimits());
                RunFiles.save(savedRun, runner.checkpoint(), boundedLimits);
                var document = Artifacts.load(savedRun);
                RunCheckpoint restored = RunFiles.decode(document).orElseThrow();
                // Terminal continuation retains actual consumed cursor, two observed losses and weight 1.125.
                if (restored.progress().completedBatches() != 2
                        || restored.source().epoch() != 1 || restored.source().position() != 1
                        || restored.validationSource().orElseThrow().position() != 1
                        || restored.metrics().learningRate().orElseThrow().updates() != 2
                        || restored.metrics().lossHistory().size() != 2
                        || restored.model().state().data("model/weight")
                        .get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 1.125)
                    throw new AssertionError("Saved run continuation");
            } finally { Files.deleteIfExists(savedRun); }
        }
        // @end region="runner"
    }

    public static void inferenceAndFunctions() {
        // @start region="inferenceAndFunctions"
        var weightDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var inputDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor declaredWeight = Tensor.input(weightDescriptor);
        var modelSchema = new StateSchema(List.of(
                new StateEntry("model/weight", StateRole.PARAMETER, weightDescriptor)));
        var initialValues = StateSnapshot.copyOf(modelSchema,
                Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(inputDescriptor), modelSchema,
                Map.of("model/weight", declaredWeight), initialValues,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        // Before: scalar F64 weight = 2; model input/output F64[1].
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var inference = Execution.on(runtime).inference(model).specializationLimit(2).compile()) {
            if (inference.isPolymorphic()) throw new AssertionError("Cache limit must not change static compilation");
            double prediction = inference.run(List.of(HostValue.doubles(Shape.of(1), 3)))
                    .getFirst().toDoubleArray()[0]; // y = 2*3 = 6, weight unchanged.
            Tensor input = Tensor.input(DataType.FLOAT64,
                    Shape.ofDimensions(new io.github.pho001.synaptik.tensor.shape.DynamicDimension("N")));
            try (var function = Execution.on(runtime).function(input.mul(input).sum())
                    .inputs(input).gradients(input).compilePolymorphic(2)) {
                var result = function.run(List.of(HostValue.doubles(Shape.of(2), 2, 3)));
                // Forward F64 scalar = 13; gradient F64[2] = [4,6].
                if (prediction != 6 || result.getFirst().toDoubleArray()[0] != 13
                        || result.get(1).toDoubleArray()[1] != 6) throw new AssertionError("Inference/function");
                var wider = function.run(List.of(HostValue.doubles(Shape.of(3), 1, 2, 3)));
                // A second concrete signature reuses the same capture: scalar 14, gradient [2,4,6].
                if (wider.getFirst().toDoubleArray()[0] != 14 || function.specializationCount() != 2)
                    throw new AssertionError("Concrete specialization");
            }
        }
        // @end region="inferenceAndFunctions"
    }

    public static void optimizerPolicies() {
        // @start region="optimizerPolicies"
        Optimizer sgd = new Sgd(.125, .5, 0).nesterov(true);
        Optimizer adam = new Adam(.01, .9, .99, .0001, .001);
        Optimizer adamW = new AdamW(.01, .9, .99, .0001, .001);
        var group = new ParameterGroup(List.of("model/weight"), adamW);
        var scaling = new LossScaling(8, 2, 2, .5f, 1, 64);
        var schedule = LearningRateSchedule.warmupCosine(2, 10).minRatio(.1);
        var constant = LearningRateSchedule.constant();
        var monitor = ValidationMonitor.minimize("loss").minDelta(.001).patience(3);
        var plateau = ReduceLROnPlateau.minimize("loss").factor(.5).patience(2).minRate(.00001);
        var runtimeRate = new io.github.pho001.synaptik.training.schedule.LearningRateState(0, .125, 1);
        // Runtime factors are finite in [0,1]; base .125 * factor 1 gives effective rate .125.
        // Frozen configuration only: no parameter, moment, scaler or run progress has changed.
        // These coefficients are representable for the F64 scalar model; graph capture still validates dtype.
        // @end region="optimizerPolicies"
        if (sgd.learningRate() != .125 || adam.weightDecay() != .001
                || group.paths().size() != 1 || scaling.initialScale() != 8
                || schedule.initialFactor() != .5 || monitor.patience().orElseThrow() != 3
                || plateau.factor() != .5 || runtimeRate.rate() != .125 || constant.initialFactor() != 1)
            throw new AssertionError("Frozen policies");
    }

    public static void embeddingRows() throws Exception {
        // @start region="embeddingRows"
        Path glove = Files.createTempFile("synaptik-doc-vectors-", ".txt");
        try {
            Files.writeString(glove, "cat 1 3\ndog 3 5\n");
            var vocabulary = io.github.pho001.synaptik.data.text.WhitespaceTokenizer.of(List.of("cat", "dog"));
            var table = new io.github.pho001.synaptik.data.embedding.GloveSource(glove)
                    .alignTo(vocabulary)
                    .padding(io.github.pho001.synaptik.data.embedding.EmbeddingRow.zero())
                    .unknown(io.github.pho001.synaptik.data.embedding.EmbeddingRow.mean())
                    .missingTokens(io.github.pho001.synaptik.data.embedding.MissingTokens.ERROR).load();
            var weights = EmbeddingWeights.copyOf(table.rows(), table.dimension(), table.values());
            // Detached F32[4,2]: PAD [0,0], UNK [2,4], cat [1,3], dog [3,5].
            if (weights.vocabularySize() != 4 || weights.embeddingSize() != 2
                    || weights.copyValues()[3] != 4) throw new AssertionError("Aligned embeddings");
        } finally { Files.deleteIfExists(glove); }
        // @end region="embeddingRows"
    }

    public static void embeddingPolicies() throws Exception {
        // @start region="embeddingPolicies"
        Path glove = Files.createTempFile("synaptik-doc-missing-vectors-", ".txt");
        try {
            Files.writeString(glove, "cat 1 3\nfallback 9 11\n");
            var vocabulary = io.github.pho001.synaptik.data.text.WhitespaceTokenizer.of(List.of("cat", "dog"));
            var source = new io.github.pho001.synaptik.data.embedding.GloveSource(glove)
                    .alignTo(vocabulary)
                    .padding(io.github.pho001.synaptik.data.embedding.EmbeddingRow.zero())
                    .unknown(io.github.pho001.synaptik.data.embedding.EmbeddingRow.fromToken("fallback"));
            boolean rejected = false;
            try {
                source.missingTokens(io.github.pho001.synaptik.data.embedding.MissingTokens.ERROR).load();
            } catch (IllegalArgumentException expected) {
                rejected = expected.getMessage().contains("dog");
            }
            var zero = source.missingTokens(io.github.pho001.synaptik.data.embedding.MissingTokens.ZERO).load();
            var unknown = source.missingTokens(io.github.pho001.synaptik.data.embedding.MissingTokens.USE_UNKNOWN).load();
            var mean = source.unknown(io.github.pho001.synaptik.data.embedding.EmbeddingRow.mean()).load();
            // Before: only cat is found among ordinary target tokens; dog is absent.
            // After: detached F32[4,2] tables; dog is [0,0], [9,11], or found-ordinary mean [1,3].
            // PAD stays [0,0]. Changing this cold builder never mutates previously loaded tables.
            if (!rejected || zero.values()[6] != 0 || unknown.values()[6] != 9
                    || unknown.values()[7] != 11 || mean.values()[6] != 1
                    || mean.values()[7] != 3 || zero.values()[2] != 9)
                throw new AssertionError("Independent reserved and missing-row policies");
        } finally { Files.deleteIfExists(glove); }
        // @end region="embeddingPolicies"
    }

    public static void validationControllers() {
        // @start region="validationControllers"
        var monitor = ValidationMonitor.minimize("loss").minDelta(.1).patience(2);
        MonitorState history = MonitorState.initial();
        history = history.observe(0, new MetricTotal("loss", 4, 2), monitor); // weighted mean 2, best epoch 0.
        history = history.observe(1, new MetricTotal("loss", 3.9, 2), monitor); // mean 1.95: delta .05, not enough.
        history = history.observe(2, new MetricTotal("loss", 0, 0), monitor); // no observation: patience unchanged.
        if (history.badEpochs() != 1 || history.shouldStop(monitor)) throw new AssertionError("Empty observation");
        history = history.observe(3, new MetricTotal("loss", 4, 2), monitor);
        if (!history.shouldStop(monitor) || history.bestEpoch().orElseThrow() != 0)
            throw new AssertionError("Early stopping");
        var reduction = ReduceLROnPlateau.minimize("loss").factor(.5).patience(1).minRate(.01);
        var first = PlateauState.initial().observe(0, new MetricTotal("loss", 2, 1), reduction, .125);
        var second = first.state().observe(1, new MetricTotal("loss", 2, 1), reduction, first.baseRate());
        // Independent plateau history proposes base .0625; this pure decision does not mutate a session.
        if (second.baseRate() != .0625 || second.state().reductions() != 1)
            throw new AssertionError("Plateau decision");
        // @end region="validationControllers"
    }

    public static void runtimeSelection() throws Exception {
        // @start region="runtimeSelection"
        var weightDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var inputDescriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor declaredWeight = Tensor.input(weightDescriptor);
        var modelSchema = new StateSchema(List.of(
                new StateEntry("model/weight", StateRole.PARAMETER, weightDescriptor)));
        var initialValues = StateSnapshot.copyOf(modelSchema,
                Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(inputDescriptor), modelSchema,
                Map.of("model/weight", declaredWeight), initialValues,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        // Before: scalar F64 weight = 2; model input/output F64[1].
        var batch = new TrainingBatch(List.of(HostValue.doubles(Shape.of(1), 1),
                HostValue.doubles(Shape.of(1), 0)), 1);
        var target = RuntimeConfiguration.cpu("xla");
        var settings = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.OFF, 30, false);
        var preparationTarget = RuntimeOptimization.preparationTargets(target, settings).getFirst();
        io.github.pho001.synaptik.artifact.ModelArtifact frozen;
        try (var runtime = Runtimes.open(preparationTarget);
             var session = Execution.on(runtime).training(model)
                     .objective(model.outputDescriptors().getFirst(), (p, t) -> p.sub(t).mul(p.sub(t)).sum())
                     .optimizer(new Sgd(.125)).compile()) {
            frozen = session.artifact(); // Detached frozen state before any real user update: weight 2.
        }
        Execution.validateInputs(frozen.program(), Execution.Phase.TRAINING,
                batch.inputs().stream().map(HostValue::descriptor).toList(), Map.of());
        // Metadata-only training ABI admission leaves frozen weight 2 and the detached inputs unchanged.
        var workload = new RuntimeOptimization.Workload(frozen, List.of(batch), true, 1,
                "documentation-scalar-batch-v1", List.of());
        var messages = new java.util.ArrayList<String>();
        var selected = RuntimeOptimization.select(target, settings, workload, Map.of(),
                null, () -> false, messages::add);
        // Explicit target + OFF keeps that concrete target without measurements or a disk cache.
        var restored = RuntimeOptimization.restore(target, settings, workload, selected.configuration());
        var recorded = RuntimeOptimization.savedProfile(selected.configuration()).orElseThrow();
        if (!recorded.equals(restored.profile()) || !recorded.selected().equals(restored.selected())
                || recorded.medianBatchNanos().isPresent() || !recorded.attempts().isEmpty())
            throw new AssertionError("Detached, unmeasured profile");
        var transition = RuntimeTransition.verify(target, restored.selected(), workload, () -> false, messages::add);
        // Private compatibility probes execute real updates; the original detached checkpoint stays weight 2.
        if (!restored.cached() || transition.status() != RuntimeTransition.Status.VERIFIED
                || frozen.state().data("model/weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 2)
            throw new AssertionError("Private profile/transition state");
        // @end region="runtimeSelection"
    }

    public static void capturedStep() {
        // @start region="capturedStep"
        var scalar = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        Tensor weight = Tensor.input(scalar);
        Tensor input = Tensor.input(scalar);
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, scalar)));
        var modelValues = StateSnapshot.copyOf(schema,
                Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Tensor objective = weight.mul(input);
        var request = new TrainingRequest(objective, List.of(input), schema,
                Map.of("model/weight", weight), List.of("model/weight"), Map.of(),
                Optional.of(new LossScaling(8, 2, 2, .5f, 1, 64)),
                Map.of("loss", new MetricValue(objective, Tensor.scalar(ScalarValue.int64(1)))),
                Optional.of(LearningRateSchedule.constant()),
                List.of(new ParameterGroup(List.of("model/weight"), new Sgd(.125))), true);
        Optimizer optimizer = new Sgd(.125);
        TrainingStep step = TrainingStep.capture(request, optimizer);
        // Use the traced overload instead when capture timing is needed.
        var phases = new ArrayList<TracePhase>();
        TrainingStep.capture(request, optimizer, TraceContext.of(event -> phases.add(event.phase())));
        if (!phases.equals(List.of(TracePhase.CAPTURE))) throw new AssertionError("Training capture trace");
        var completeValues = step.initialState(modelValues);
        // Cold initialization copies exact F64 model weight 2 and seeds scale 8 plus LR base .125/factor 1.
        String scaleName = "training/loss_scale/scale"; // Named auxiliary entry exposed by step.schema().
        if (completeValues.data("model/weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 2
                || completeValues.data(scaleName).get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0) != 8)
            throw new AssertionError("Explicit auxiliary state initialization");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).training(step).initialState(modelValues).compile()) {
            double loss = session.run(List.of(HostValue.doubles(Shape.scalar(), 3))).toDoubleArray()[0];
            // Before: F64 scalar w=2, x=3. Loss=6, gradient=3; after SGD w=1.625, count=1.
            if (loss != 6 || session.readState("model/weight", 0, 1).values().toDoubleArray()[0] != 1.625
                    || session.learningRateState().updates() != 1)
                throw new AssertionError("Captured step");
        }
        // @end region="capturedStep"
    }

    public static void polymorphicTraining() {
        // @start region="polymorphicTraining"
        var scalar = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var variableBatch = new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(
                new io.github.pho001.synaptik.tensor.shape.DynamicDimension("batch")));
        Tensor weight = Tensor.input(scalar);
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, scalar)));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(variableBatch), schema,
                Map.of("model/weight", weight),
                StateSnapshot.copyOf(schema, Map.of("model/weight", MemorySegment.ofArray(new double[]{2}))),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).training(model)
                     .objective(variableBatch, (p, t) -> p.sub(t).mul(p.sub(t)).sum())
                     .optimizer(new Sgd(.125)).learningRate(LearningRateSchedule.constant())
                     .gradientAccumulation().specializationLimit(2).compile()) {
            double firstLoss = session.run(List.of(HostValue.doubles(Shape.of(1), 1),
                    HostValue.doubles(Shape.of(1), 0))).toDoubleArray()[0]; // loss 4; scalar w: 2 -> 1.5.
            var x = HostValue.doubles(Shape.of(2), 1, 1);
            var y = HostValue.doubles(Shape.of(2), 0, 0);
            try (var deviceX = runtime.upload(x.descriptor(), x.data());
                 var deviceY = runtime.upload(y.descriptor(), y.data());
                 var result = session.step(List.of(deviceX, deviceY));
                 var prediction = session.infer(List.of(deviceX))) {
                // Same scalar state, new batch shape: pre-update loss 4.5, gradient 6, w: 1.5 -> .75.
                // infer observes current w=.75, so its F64[2] publication is [.75,.75].
                if (firstLoss != 4 || MemorySegment.ofArray(result.loss().toHost())
                        .get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 4.5
                        || MemorySegment.ofArray(prediction.outputs().getFirst().toHost())
                        .get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != .75
                        || session.stateVersion() != 2 || deviceX.isClosed() || deviceY.isClosed()
                        || result.isClosed() || result.outputs().isEmpty()
                        || !result.hasLearningRate() || !result.hasAccumulation() || !result.hasOptimizerUpdates()
                        || MemorySegment.ofArray(result.learningRateFactor().toHost())
                        .get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 1
                        || MemorySegment.ofArray(result.optimizerUpdates().toHost())
                        .get(ValueLayout.JAVA_LONG_UNALIGNED, 0) != 2
                        || MemorySegment.ofArray(result.pendingGradientBatches().toHost())
                        .get(ValueLayout.JAVA_LONG_UNALIGNED, 0) != 0)
                    throw new AssertionError("Polymorphic shared state and borrowed inputs");
            }
        }
        // @end region="polymorphicTraining"
    }

    public static void oneShotComputeAndBackward() {
        // @start region="oneShotComputeAndBackward"
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor squares = input.mul(input);
        Tensor objective = squares.sum();
        var bindings = Map.of(input, HostValue.doubles(Shape.of(2), 2, 3));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            Execution execution = Execution.on(runtime);
            HostValue sum = execution.compute(objective, bindings);
            List<HostValue> forward = execution.compute(List.of(squares, objective), bindings);
            BackwardResult backward = execution.backward(objective, List.of(input), bindings);
            // Before: detached F64[2] input [2,3], with no attached gradient or mutable model state.
            // After: sum F64 scalar 13; forward F64[2] [4,9] then scalar 13;
            // backward objective scalar 13 and gradient F64[2] [4,6]. Inputs are unchanged.
            if (sum.toDoubleArray()[0] != 13 || forward.getFirst().toDoubleArray()[0] != 4
                    || forward.getFirst().toDoubleArray()[1] != 9 || forward.get(1).toDoubleArray()[0] != 13
                    || backward.objective().toDoubleArray()[0] != 13
                    || backward.gradients().getFirst().toDoubleArray()[0] != 4
                    || backward.gradients().getFirst().toDoubleArray()[1] != 6)
                throw new AssertionError("One-shot forward and backward");
        }
        // @end region="oneShotComputeAndBackward"
    }

    public static void seededHostFactories() {
        // @start region="seededHostFactories"
        Shape shape = Shape.of(2);
        HostValue normal = HostValue.randomNormal(DataType.FLOAT64, shape, 17, 0, 1);
        HostValue uniform = HostValue.randomUniform(DataType.FLOAT32, shape, 17, -1, 1);
        HostValue integers = HostValue.randomInt(DataType.INT64, shape, 17, 7, 8);
        HostValue successes = HostValue.randomBernoulli(DataType.BOOL, shape, 17, 1);
        // Detached outputs: F64[2] Gaussian draws; F32[2] in rounded [-1,1];
        // I64[2] [7,7]; BOOL[2] [true,true]. No graph or runtime RNG state is changed.
        var normalOracle = new java.util.Random(17);
        var uniformOracle = new java.util.Random(17);
        if (normal.toDoubleArray()[0] != normalOracle.nextGaussian()
                || normal.toDoubleArray()[1] != normalOracle.nextGaussian()
                || uniform.toFloatArray()[0] != (float) uniformOracle.nextDouble(-1, 1)
                || uniform.toFloatArray()[1] != (float) uniformOracle.nextDouble(-1, 1)
                || integers.toLongArray()[0] != 7 || integers.toLongArray()[1] != 7
                || successes.toByteArray()[0] != 1 || successes.toByteArray()[1] != 1)
            throw new AssertionError("Seeded host sampling");
        // @end region="seededHostFactories"
    }

    public static void tracing() {
        // @start region="tracing"
        var totals = new TraceStatistics();
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(2));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"), totals.context())) {
            var execution = Execution.on(runtime, totals.context());
            HostValue answer = execution.compute(input.mul(input).sum(),
                    Map.of(input, HostValue.doubles(Shape.of(2), 2, 3)));
            List<TraceStatistics.PhaseStats> phases = totals.snapshot();
            // Input F64[2] [2,3] -> detached scalar 13. Both runtime and capture use the same sink.
            // Counters observe real work; phase durations can overlap and are not additive wall time.
            if (answer.toDoubleArray()[0] != 13 || phases.stream().noneMatch(phase -> phase.count() > 0))
                throw new AssertionError("Real execution trace");
        }
        // @end region="tracing"
    }

    public static void pipelineAndSplit() throws Exception {
        // @start region="pipelineAndSplit"
        Path directory = Files.createTempDirectory("synaptik-doc-pipeline-");
        try {
            for (int i = 1; i <= 4; i++) Files.writeString(directory.resolve("sample" + i + ".txt"), Integer.toString(i));
            Path manifest = Files.createDirectory(directory.resolve("lists")).resolve("manifest.tsv");
            Files.writeString(manifest,
                    "sample1.txt\t0\nsample2.txt\t0\nsample3.txt\t0\nsample4.txt\t0\n");
            var rows = io.github.pho001.synaptik.data.ManifestRow.read(manifest, directory);
            if (!rows.getFirst().path().equals(directory.resolve("sample1.txt").toAbsolutePath().normalize())
                    || !rows.getFirst().targetValues().equals("0")) throw new AssertionError("Manifest path and label");
            Path properties = directory.resolve("pipeline.properties");
            Files.writeString(properties, "reader=numeric\nmanifest=lists/manifest.tsv\nbatch.size=1\n"
                    + "batch.last=REQUIRE_FULL\nshuffle=false\nprefetch=0\n"
                    + "numeric.dtype=FLOAT64\nnumeric.shape=1\ntarget.dtype=FLOAT64\ntarget.shape=\n");
            var pipeline = PipelineConfig.load(properties);
            var restored = PipelineConfig.restore(properties, pipeline.configuration());
            List<PipelineConfig.PreviewSample> preview = pipeline.previewSamples(2, 32);
            // Detached F64[1] values in manifest order, independent of next-batch membership.
            if (preview.size() != 2 || !(preview.getFirst() instanceof PipelineConfig.NumericPreview firstSample)
                    || !(preview.getLast() instanceof PipelineConfig.NumericPreview secondSample)
                    || !firstSample.path().equals(directory.resolve("sample1.txt"))
                    || firstSample.value().toDoubleArray()[0] != 1
                    || secondSample.value().toDoubleArray()[0] != 2) throw new AssertionError("Decoded source examples");
            try (var source = restored.open()) {
                var initialCursor = source.snapshot();
                TrainingBatch first = source.peek();
                // Per sample F64[1] [1] + scalar target 0 -> batch F64[1,1] [[1]] + F64[1] [0].
                if (first.inputs().getFirst().toDoubleArray()[0] != 1 || source.batchesPerEpoch() != 4
                        || rows.size() != 4 || !pipeline.sampleRows().equals(rows) || pipeline.batchSize() != 1
                        || !pipeline.configurationPath().equals(properties.toAbsolutePath().normalize())
                        || pipeline.inputNames().size() != 2 || pipeline.sourcePaths().size() != 6
                        || pipeline.summary().isBlank()) throw new AssertionError("Pipeline metadata");
                source.advance();
                source.validateRestore(initialCursor);
                source.restore(initialCursor);
                if (source.peek().inputs().getFirst().toDoubleArray()[0] != 1) throw new AssertionError("Pipeline cursor");
            }
            var ordered = io.github.pho001.synaptik.data.sampling.SplitOrder.ORDERED;
            var selected = ordered.select(rows.size(), 2, 17);
            if (!selected.stream().boxed().toList().equals(List.of(2, 3))) throw new AssertionError("Validation indices");
            var request = new io.github.pho001.synaptik.execution.run.data.DataSplits.Request(properties, true,
                    directory.resolve("partitions"), .5, 17, ordered, List.of());
            var randomRequest = new io.github.pho001.synaptik.execution.run.data.DataSplits.Request(properties, true,
                    directory.resolve("random-partitions"), .5, 17,
                    io.github.pho001.synaptik.data.sampling.SplitOrder.RANDOM, List.of());
            var randomPlan = io.github.pho001.synaptik.execution.run.data.DataSplits.plan(randomRequest);
            // RANDOM uses seed 17 for membership; planning alone creates no destination or moves no cursor.
            if (randomPlan.validationSamples() != 2 || Files.exists(randomRequest.destination()))
                throw new AssertionError("Seeded random split planning");
            var plan = io.github.pho001.synaptik.execution.run.data.DataSplits.plan(request);
            var observed = new java.util.ArrayList<io.github.pho001.synaptik.execution.run.data.DataSplits.Progress>();
            var result = io.github.pho001.synaptik.execution.run.data.DataSplits.create(plan, () -> false, observed::add);
            // ORDERED sample split: train [1,2], validation [3,4]; each new source has two full batches.
            try (var train = PipelineConfig.load(result.training()).open();
                 var validation = PipelineConfig.load(result.validation()).open()) {
                if (plan.trainingSamples() != 2 || result.trainingSamples() != 2 || result.validationSamples() != 2
                        || !result.training().equals(plan.training()) || !result.validation().equals(plan.validation())
                        || train.examplesPerEpoch() != 2 || validation.examplesPerEpoch() != 2
                        || train.peek().inputs().getFirst().toDoubleArray()[0] != 1
                        || validation.peek().inputs().getFirst().toDoubleArray()[0] != 3 || observed.isEmpty())
                    throw new AssertionError("Published physical split");
            }
        } finally {
            try (var paths = Files.walk(directory)) {
                for (Path path : paths.sorted(java.util.Comparator.reverseOrder()).toList()) Files.deleteIfExists(path);
            }
        }
        // @end region="pipelineAndSplit"
    }

    public static void stateWindow() {
        // @start region="stateWindow"
        var original = new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 2));
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, original)));
        var saved = StateSnapshot.copyOf(schema,
                Map.of("model/weight", MemorySegment.ofArray(new double[]{1, 2, 3, 4})));
        StateSlice copied = StateSlice.from(saved, "model/weight", 1, 2);
        StateSlice supplied = new StateSlice("model/weight", original, 1,
                HostValue.doubles(Shape.of(2), 2, 3), java.util.OptionalLong.empty());
        // Original F64[2,2] [[1,2],[3,4]] stays unchanged. Each window is F64[2] [2,3].
        // descriptor() retains [2,2]; values().descriptor() is [2]; saved windows have no live version.
        if (!copied.descriptor().shape().equals(Shape.of(2, 2))
                || !supplied.values().descriptor().shape().equals(Shape.of(2))
                || copied.values().toDoubleArray()[0] != 2 || supplied.values().toDoubleArray()[1] != 3
                || copied.stateVersion().isPresent() || supplied.stateVersion().isPresent())
            throw new AssertionError("Original state versus flattened window");
        // @end region="stateWindow"
    }

    public static void sourceAdapters() throws Exception {
        // @start region="sourceAdapters"
        var rows = List.of(List.of(HostValue.doubles(Shape.scalar(), 1)),
                List.of(HostValue.doubles(Shape.scalar(), 2)));
        var dataset = new io.github.pho001.synaptik.data.Dataset<List<HostValue>>() {
            public int size() { return rows.size(); }
            public List<HostValue> get(int index) { return rows.get(index); }
            public java.util.Optional<String> identity() { return java.util.Optional.of("doc-scalars-1-2-v1"); }
        }; // Deterministic indexed CPU provider; no native state or retained resources.
        try (var eager = BatchSources.from(dataset).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL)
                     .shuffle(17).ordered().build();
             var lazy = BatchSources.lazy(dataset)
                     .sampleDescriptors(List.of(new TensorDescriptor(DataType.FLOAT64, Shape.scalar())))
                     .batchSize(1).lastBatch(LastBatch.REQUIRE_FULL)
                     .shuffle(17).ordered().seed(17).prefetch(1).build()) {
            for (BatchSource source : List.of(eager, lazy)) {
                var start = source.snapshot();
                // Exercise each concrete provider before transferring its pristine cursor to the composite.
                if (source.inputSignatures().size() != 1 || source.inputSignatures().getFirst().size() != 1
                        || source.batchesPerEpoch() != 2 || source.examplesPerEpoch() != 2)
                    throw new AssertionError("Child geometry");
                TrainingBatch pending = source.peek();
                if (source.peek() != pending || pending.inputs().getFirst().toDoubleArray()[0] != 1)
                    throw new AssertionError("Child non-consuming peek");
                source.advance();
                source.peek();
                source.advance();
                if (source.peek() != null) throw new AssertionError("Child epoch boundary");
                source.nextEpoch();
                source.validateRestore(start);
                source.restore(start); // Back to epoch 0, position 0; no prefetch is serialized.
            }
            try (var buckets = BatchSources.bucketed(List.of(eager, lazy), false, 17)) {
                // Ownership of eager/lazy transfers to buckets; their extra close calls are idempotent.
                // Before: scalar samples 1,2 in each child; global cursor epoch=0, position=0.
                var initial = buckets.snapshot();
                TrainingBatch first = buckets.peek(); // Non-consuming, collated F64[1] [1].
                if (buckets.peek() != first || first.inputs().getFirst().toDoubleArray()[0] != 1
                        || buckets.inputSignatures().size() != 1 || buckets.inputSignatures().getFirst().size() != 1
                        || buckets.batchesPerEpoch() != 4 || buckets.examplesPerEpoch() != 4)
                    throw new AssertionError("Adapter declarations and peek");
                buckets.advance(); // Only acknowledgement changes authoritative position: 0 -> 1.
                buckets.validateRestore(initial); // Cold preflight does not move the cursor.
                if (buckets.snapshot().position() != 1) throw new AssertionError("Nonmutating preflight");
                buckets.restore(initial); // Atomically restore all child/global cursors, excluding prefetch.
                for (int i = 0; i < 4; i++) {
                    if (buckets.peek() == null) throw new AssertionError("Global epoch ended early");
                    buckets.advance();
                }
                if (buckets.peek() != null) throw new AssertionError("Global epoch boundary");
                buckets.nextEpoch(); // Admitted only at EOF; epoch 0 -> 1, position -> 0.
                if (buckets.snapshot().epoch() != 1 || buckets.snapshot().position() != 0)
                    throw new AssertionError("Next global epoch");
            }
        } // Composite closes both children, including the lazy CPU worker; dataset is only borrowed.
        // @end region="sourceAdapters"
    }

    public static void batchFiles() throws Exception {
        // @start region="batchFiles"
        var first = new TrainingBatch(List.of(HostValue.doubles(Shape.of(1), 1)), 1);
        var second = new TrainingBatch(List.of(HostValue.doubles(Shape.of(1), 2)), 1);
        var batches = List.of(first, second);
        var signature = List.of(first.inputs().getFirst().descriptor());
        var limits = io.github.pho001.synaptik.execution.run.data.BatchFileLimits.defaults();
        var boundedLimits = new io.github.pho001.synaptik.execution.run.data.BatchFileLimits(
                4096, 2, 1, 1, 8, 8); // Two F64[1] records, bounded before file/array allocation.
        Path path = Files.createTempFile("synaptik-doc-batches-", ".synbatch");
        try {
            io.github.pho001.synaptik.execution.run.data.BatchFiles.save(path, batches);
            io.github.pho001.synaptik.execution.run.data.BatchFiles.save(path, batches, boundedLimits);
            io.github.pho001.synaptik.execution.run.data.BatchFiles.write(path, signature, 2, batches);
            io.github.pho001.synaptik.execution.run.data.BatchFiles.write(path, signature, 2, batches, boundedLimits);
            // Before: detached F64[1] batches [1], [2]. Each publication replaces the same checked file.
            try (var defaults = io.github.pho001.synaptik.execution.run.data.BatchFiles.open(path);
                 var bounded = io.github.pho001.synaptik.execution.run.data.BatchFiles.open(path, limits);
                 var seeded = io.github.pho001.synaptik.execution.run.data.BatchFiles.open(path, 17, false);
                 var source = io.github.pho001.synaptik.execution.run.data.BatchFiles.open(path, 17, false, limits)) {
                var start = source.snapshot();
                source.peek();
                source.advance();
                // After one acknowledgement: position 1, next value 2; the file and host inputs are unchanged.
                if (source.snapshot().position() != 1 || source.peek().inputs().getFirst().toDoubleArray()[0] != 2
                        || defaults.batchesPerEpoch() != 2 || bounded.examplesPerEpoch() != 2
                        || seeded.peek().inputs().getFirst().toDoubleArray()[0] != 1)
                    throw new AssertionError("Fixed-file ownership and ordering");
                source.validateRestore(start);
                source.restore(start);
                if (source.peek().inputs().getFirst().toDoubleArray()[0] != 1)
                    throw new AssertionError("Fixed-file cursor");
                if (!source.inputSignatures().equals(List.of(signature)))
                    throw new AssertionError("Fixed-file signature");
                source.advance();
                source.peek();
                source.advance();
                if (source.peek() != null) throw new AssertionError("Fixed-file EOF");
                source.nextEpoch();
                if (source.snapshot().epoch() != 1) throw new AssertionError("Fixed-file next epoch");
            } // Every source closes its own file channel before replacement/deletion.
        } finally { Files.deleteIfExists(path); }
        // @end region="batchFiles"
    }

    public static void runtimePolicies() {
        // @start region="runtimePolicies"
        var defaults = RuntimeOptimization.Settings.defaults(); // AUTO, 30 s, no refresh.
        var automatic = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.AUTO, 30, false);
        var search = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.ON, 60, true);
        var explicit = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.OFF, 30, false);
        // Save the policy, not the one-shot refresh request.
        var reopened = RuntimeOptimization.Settings.saved(search.configuration());
        // Before/after: immutable policies only; no compilation, measurement, state or source consumption.
        // AUTO searches default targets; ON additionally requests advertised profiles.
        // OFF disables extra profiles, not default-target measurement when provider/device is automatic.
        if (!defaults.equals(automatic) || !search.refresh()
                || !reopened.equals(new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.ON, 60, false))
                || search.autotuning() != RuntimeOptimization.Autotuning.ON
                || explicit.autotuning() != RuntimeOptimization.Autotuning.OFF)
            throw new AssertionError("Runtime selection policies");
        // @end region="runtimePolicies"
    }

    public static void metricMetadata() throws Exception {
        // @start region="metricMetadata"
        var empty = MetricProgress.empty(List.of("loss"));
        var observed = new MetricProgress(1, List.of(new MetricTotal("loss", 6, 3)));
        var validation = new ValidationProgress(1, 1, 3, 3, 0, observed);
        var epoch = new EpochMetrics(0, observed, Optional.of(observed),
                java.util.OptionalDouble.of(7));
        var training = new RunMetrics(RunStage.TRAINING, empty, Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                Optional.empty(), List.of());
        var validating = new RunMetrics(RunStage.VALIDATION, observed, Optional.of(validation),
                Optional.of(epoch), Optional.empty(), Optional.empty(), Optional.empty(),
                Optional.empty(), List.of(LossPoint.from(epoch)));
        var noMetrics = RunMetrics.trainingOnly();
        var plotted = new LossPoint(0, LossPoint.loss(observed), java.util.OptionalDouble.empty());
        if (!noMetrics.training().totals().isEmpty() || plotted.training().orElseThrow() != 2)
            throw new AssertionError("Empty metadata and direct weighted-loss extraction");
        var plan = RunOptions.epochs(2);
        var policy = plan.monitor(ValidationMonitor.minimize("loss").patience(3))
                .reduceOnPlateau(ReduceLROnPlateau.minimize("loss").patience(2)).accumulationSteps(2);
        // Before: no observations. After: detached weighted loss=6/3=2, raw batch objective mean=7.
        // Stage describes mathematics, not lifecycle; these records do not execute or update model state.
        if (empty.totals().getFirst().value().isPresent() || MetricProgress.empty().observedBatches() != 0
                || observed.totals().getFirst().value().orElseThrow() != 2
                || validating.stage() != RunStage.VALIDATION || !training.lossHistory().isEmpty()
                || validating.lossHistory().getFirst().training().orElseThrow() != 2
                || epoch.trainingBatchMean().orElseThrow() != 7
                || policy.accumulationSteps() != 2 || plan.accumulationSteps() != 1
                || plan.monitor().isPresent() || plan.plateau().isPresent()
                || !MetricDirection.MIN.improves(1, 2, .5) || !MetricDirection.MAX.improves(3, 2, .5)
                || MetricDirection.MIN.improves(1.5, 2, .5))
            throw new AssertionError("Detached metric semantics");
        var samples = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.scalar(), 1))));
        try (var source = BatchSources.from(samples).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var cursor = source.snapshot();
            var progress = new RunProgress(0, 0, 0, java.util.OptionalDouble.empty(), 0, 0);
            RunValidation.validateProgress(new RunOptions(2), cursor, progress,
                    source.batchesPerEpoch(), source.examplesPerEpoch());
            RunValidation.validateMetrics(List.of("loss"), List.of(), cursor, null, source, null, training);
            if (source.snapshot().position() != 0) throw new AssertionError("Preflight consumed data");
        }
        // @end region="metricMetadata"
    }

    public static void pathIdentity() throws Exception {
        // @start region="pathIdentity"
        Path directory = Files.createTempDirectory("synaptik-doc-paths-");
        try {
            Path input = directory.resolve("source.bin");
            Files.writeString(input, "not a Synaptik document");
            Path alias = directory.resolve("nested/../source.bin").normalize();
            boolean same = ArtifactPaths.sameTarget(input, alias);
            // A header match still requires authoritative loading. Aliases compare without modifying either path.
            if (!same || Artifacts.hasHeader(input))
                throw new AssertionError("Path identity and model header");
        } finally {
            Files.deleteIfExists(directory.resolve("source.bin"));
            Files.deleteIfExists(directory);
        }
        // @end region="pathIdentity"
    }

    public static void runControls() throws Exception {
        // @start region="runControls"
        var scalar = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var input = new TensorDescriptor(DataType.FLOAT64, Shape.of(1));
        Tensor weight = Tensor.input(scalar);
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, scalar)));
        var initial = StateSnapshot.copyOf(schema, Map.of("model/weight", MemorySegment.ofArray(new double[]{2})));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(input), schema,
                Map.of("model/weight", weight), initial,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("model/weight"))));
        var samples = Datasets.memory(List.of(List.of(HostValue.doubles(Shape.scalar(), 1),
                HostValue.doubles(Shape.scalar(), 0))));
        try (var source = BatchSources.from(samples).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var training = Execution.on(runtime).training(model)
                    .objective(input, (p, t) -> p.sub(t).mul(p.sub(t)).sum())
                    .optimizer(new Sgd(.125));
            var runner = TrainingRunner.create(training, source, null, RunOptions.epochs(2));
            try (runner) {
                if (runner.snapshot().phase() != RunPhase.READY) throw new AssertionError("Initial phase");
                runner.requestPause(); // Sets a request; READY does not falsely become PAUSED.
                runner.resume(); // Clears that request before the once-only owner loop starts.
                runner.requestStop(); // Admission stops before numerical work.
                runner.run();
                RunPhase phase = runner.snapshot().phase();
                String meaning = switch (phase) {
                    case READY -> "owner loop has not entered";
                    case RUNNING -> "owner may process training or validation";
                    case PAUSED -> "owner admitted pause at a safe boundary";
                    case STOPPED -> "requested stop before target completion";
                    case COMPLETED -> "all target epochs completed";
                    case EARLY_STOPPED -> "validation patience exhausted; no automatic best restore";
                    case FAILED -> "failure; earlier commits are not rolled back";
                    case CLOSED -> "owned session resources released";
                };
                // Before/after: F64 scalar weight stays 2, source position stays 0; phase READY -> STOPPED.
                if (phase != RunPhase.STOPPED || meaning.isBlank()
                        || runner.snapshot().progress().completedBatches() != 0 || source.snapshot().position() != 0
                        || runner.modelArtifact().state().data("model/weight")
                        .get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0) != 2)
                    throw new AssertionError("Stop before admission");
            }
            if (runner.snapshot().phase() != RunPhase.CLOSED || runtime.isClosed())
                throw new AssertionError("Runner closes session, not borrowed runtime");
        } // Caller closes source/runtime after the inactive runner.
        // @end region="runControls"
    }

    public static void verify() throws Exception {
        hostValues();
        stateWindow();
        seededHostFactories();
        tracing();
        pipelineAndSplit();
        sourceAdapters();
        batchFiles();
        runtimePolicies();
        metricMetadata();
        pathIdentity();
        runControls();
        oneShotComputeAndBackward();
        capturedStep();
        polymorphicTraining();
        optimizerPolicies();
        validationControllers();
        runtimeSelection();
        inferenceAndFunctions();
        embeddingRows();
        embeddingPolicies();
        trainingAndResume();
        accumulation();
        runner();
    }
}
