package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

/** Exercises cold preparation without opening a device runtime or compiling a model. */
class RunPreparationTest {
    @TempDir Path directory;

    @Test void runPreflightChecksControlsBeforePortsAndDistinguishesNoSignatureFromNoPorts() {
        var feature = descriptor(Shape.of(2, 1));
        var program = model(feature, feature, feature, Map.of()).program();
        var none = new MetadataSource(List.of());
        var empty = new MetadataSource(List.of(List.of()));
        var valid = new MetadataSource(List.of(List.of(feature, feature)));
        var options = RunOptions.epochs(1);
        assertThrows(IllegalArgumentException.class, () -> RunValidation.validate(program, valid, valid, options));
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> RunValidation.validateInputs(program, Execution.Phase.INFERENCE, none))
                .getMessage().startsWith("Inference source"));
        assertTrue(assertThrows(RunValidation.SignatureMismatch.class,
                () -> RunValidation.validateInputs(program, Execution.Phase.INFERENCE, empty))
                .getMessage().startsWith("Inference signature"));
        var noSignatures = assertThrows(IllegalArgumentException.class,
                () -> RunValidation.validate(program, none, null, options));
        assertTrue(noSignatures.getMessage().contains("no signatures"));
        var ports = assertThrows(RunValidation.SignatureMismatch.class,
                () -> RunValidation.validate(program, empty, null, options));
        assertEquals(0, ports.signatureIndex());
        var accumulation = assertThrows(IllegalArgumentException.class,
                () -> RunValidation.validate(program, empty, null, options.accumulationSteps(2)));
        assertTrue(accumulation.getMessage().contains("gradient accumulation"));
        var monitor = assertThrows(IllegalArgumentException.class,
                () -> RunValidation.validate(program, empty, valid, options.monitor(ValidationMonitor.minimize("missing"))));
        assertTrue(monitor.getMessage().contains("Monitor metric"));
        assertEquals(valid.inputSignatures(), RunValidation.validate(program, valid, null, options).signatures());
    }

    @Test void checksEverySignatureIncludingTargetsAndSkipsInterleavedCanonicalState() {
        var feature = descriptor(Shape.of(2, 1));
        var model = model(feature, feature, feature, Map.of());
        var source = new MetadataSource(List.of(List.of(feature, feature),
                List.of(feature, descriptor(Shape.of(3, 1)))));
        var before = source.snapshot();
        var mismatch = assertThrows(RunValidation.SignatureMismatch.class, () -> RunPreparation.checkInputs(model, source, false));
        assertEquals(1, mismatch.signatureIndex());
        assertEquals(1, mismatch.mismatch().inputIndex().orElseThrow());
        assertEquals(Execution.Phase.TRAINING, mismatch.mismatch().phase());
        assertEquals(before, source.snapshot());
        assertDoesNotThrow(() -> RunPreparation.checkInputs(model,
                new MetadataSource(List.of(List.of(feature, feature))), false));
        assertDoesNotThrow(() -> RunPreparation.checkInputs(model,
                new MetadataSource(List.of(List.of(feature, feature))), true));
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.checkInputs(model.inferenceOnly(),
                new MetadataSource(List.of(List.of(feature, feature))), false));
    }

    @Test void solvesSymbolicExpressionsAndUsesTheSeparateEvaluationTargetAbi() {
        Dimension n = new DynamicDimension("N");
        var features = descriptor(Shape.ofDimensions(n));
        var trainingTargets = descriptor(Shape.ofDimensions(DimensionExpressions.multiply(n, 2)));
        var model = model(features, trainingTargets, features, Map.of());
        var training = new MetadataSource(List.of(
                List.of(descriptor(Shape.of(2)), descriptor(Shape.of(4))),
                List.of(descriptor(Shape.of(3)), descriptor(Shape.of(6)))));
        var before = training.snapshot();
        assertDoesNotThrow(() -> RunPreparation.checkInputs(model, training, false));
        assertEquals(before, training.snapshot());
        var evaluation = new MetadataSource(List.of(List.of(descriptor(Shape.of(3)), descriptor(Shape.of(3)))));
        assertDoesNotThrow(() -> RunPreparation.checkInputs(model, evaluation, true));
        var oddTarget = assertThrows(RunValidation.SignatureMismatch.class,
                () -> RunPreparation.checkInputs(model, evaluation, false));
        assertEquals(1, oddTarget.mismatch().inputIndex().orElseThrow(), "an odd target extent cannot be twice any batch size");
        var inconsistent = new MetadataSource(List.of(List.of(descriptor(Shape.of(3)), descriptor(Shape.of(4)))));
        var conflict = assertThrows(RunValidation.SignatureMismatch.class,
                () -> RunPreparation.checkInputs(model, inconsistent, false));
        assertTrue(conflict.mismatch().inputIndex().isEmpty(), "both extents are possible independently, but bind N differently");
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.checkInputs(model, training, true));
        var fixed = model(features, trainingTargets, features, Map.of(n, 2L));
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.checkInputs(fixed, training, false));
    }

    @Test void identifiesTheSecondPortOfTheFailingValidationSignatureWithoutReadingValues() {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var extents = Tensor.input(DataType.INT64, Shape.of(2));
        var total = RuntimeShapeOps.reshape(values, extents, false).sum();
        var count = Tensor.scalar(ScalarValue.int64(1));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(total, count)).withInputs(List.of(values, extents)),
                new StateSchema(List.of()), Map.of(), Map.of());
        var base = ExperimentFixture.model();
        var model = new ModelArtifact(new ModelProgram(base.program().inference(), base.program().training(),
                Map.of(), Optional.of(new EvaluationProgram(graph, List.of("sum")))), base.state());
        var valid = List.of(values.descriptor(), extents.descriptor());
        var invalid = List.of(values.descriptor(), new TensorDescriptor(DataType.INT32, Shape.of(2)));
        var source = new MetadataSource(List.of(valid, invalid));
        var javaMismatch = assertThrows(Execution.InputMismatch.class,
                () -> Execution.validateInputs(model.program(), Execution.Phase.EVALUATION, invalid));
        assertEquals(Execution.InputIssue.DESCRIPTOR, javaMismatch.reason());

        var mismatch = assertThrows(RunValidation.SignatureMismatch.class, () -> RunPreparation.checkInputs(model, source, true));
        assertEquals(Execution.Phase.EVALUATION, mismatch.mismatch().phase());
        assertEquals(1, mismatch.signatureIndex());
        assertEquals(OptionalInt.of(1), mismatch.mismatch().inputIndex());
        assertEquals(javaMismatch.reason(), assertInstanceOf(Execution.InputMismatch.class, mismatch.getCause()).reason());
        assertTrue(mismatch.getMessage().contains("Validation signature 1"), mismatch::getMessage);

        var validSource = new MetadataSource(List.of(valid));
        assertEquals(0, validSource.snapshot().position());
        assertDoesNotThrow(() -> RunPreparation.checkInputs(model, validSource, true));
        assertEquals(0, validSource.snapshot().position());
    }

    @Test void preparesSavedCheckWithoutRestoringOrResettingPoliciesAndClosesBothSources() throws Exception {
        Path data = batches("training.batch", 1);
        Path validation = batches("validation.batch", 10);
        var model = model(descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), Map.of());
        var policy = ValidationMonitor.minimize("loss").patience(7).minDelta(0.125);
        var plan = RunOptions.epochs(5).monitor(policy);
        BatchSourceState cursor;
        BatchSourceState validationCursor;
        BatchSourceState pristine;
        try (var source = BatchFiles.open(data, 918, true); var evaluation = BatchFiles.open(validation)) {
            pristine = source.snapshot();
            assertNotNull(source.peek());
            source.advance();
            cursor = source.snapshot();
            validationCursor = evaluation.snapshot();
        }
        var metrics = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.of(
                new ValidationProgress(0, 2, 4, 0, 0, MetricProgress.empty(List.of("loss")))),
                Optional.empty(), Optional.of(MonitorState.initial()),
                Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of());
        var checkpoint = new RunCheckpoint(model, plan, cursor,
                new RunProgress(1, 2, 123, OptionalDouble.of(7.125), 7.125, 1), metrics, Optional.of(validationCursor), Map.of(), RunPublication.empty());
        Path run = directory.resolve("saved.synmodel");
        RunFiles.save(run, checkpoint);
        byte[] dataBefore = Files.readAllBytes(data), validationBefore = Files.readAllBytes(validation);
        var options = CliOptions.parse("check", "--run", run.toString(), "--data", data.toString(),
                "--validation-data", validation.toString());
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.open(CliOptions.parse(
                "check", "--run", run.toString(), "--data", data.toString())));
        RunPreparation prepared = RunPreparation.open(options);
        BatchSource source = prepared.source(), evaluation = prepared.validation();
        try (prepared) {
            assertEquals(checkpoint.source(), prepared.saved().source());
            assertEquals(checkpoint.progress(), prepared.saved().progress());
            assertEquals(checkpoint.metrics(), prepared.saved().metrics());
            assertEquals(plan, prepared.runOptions());
            assertEquals(model.program(), prepared.model().program());
            assertEquals(-1, model.state().data("weight").mismatch(prepared.model().state().data("weight")));
            // The provider checks the saved sampler payload without installing it. The runner owns restore.
            assertEquals(0, source.snapshot().position());
            assertEquals(0, source.snapshot().epoch());
            assertNotEquals(cursor, source.snapshot());
            source.validateRestore(cursor);
            assertEquals(validationCursor, evaluation.snapshot());
            assertTrue(prepared.protectedInputs().containsAll(List.of(run, data, validation)));
        }
        assertThrows(IllegalStateException.class, source::inputSignatures);
        assertThrows(IllegalStateException.class, evaluation::inputSignatures);
        prepared.close();
        assertArrayEquals(dataBefore, Files.readAllBytes(data));
        assertArrayEquals(validationBefore, Files.readAllBytes(validation));
        try (var sourceAgain = BatchFiles.open(data, 918, true)) { assertEquals(pristine, sourceAgain.snapshot()); }
    }

    @Test void resumeRestoresTrainingValidationRuntimeAndFormWithoutReenteringSources() throws Exception {
        Path data = batches("training.batch", 1), validation = batches("validation.batch", 10);
        var model = model(descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), Map.of());
        Path modelFile = directory.resolve("model.synmodel"), runFile = directory.resolve("saved.synmodel");
        Artifacts.save(modelFile, model);
        var start = CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(),
                "--validation-data", validation.toString(), "--epochs", "5", "--backend", "metal", "--allocator", "bfc",
                "--memory-fraction", "0.4", "--preallocate", "--checkpoint", runFile.toString());
        RunCheckpoint checkpoint;
        try (var prepared = RunPreparation.open(start)) {
            var metrics = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.of(
                    new ValidationProgress(0, 2, 4, 0, 0, MetricProgress.empty(List.of("loss")))), Optional.empty(), Optional.empty(),
                    Optional.empty(), Optional.empty(), Optional.empty(),
                    java.util.List.of());
            checkpoint = new RunCheckpoint(model, prepared.runOptions(), prepared.source().snapshot(),
                    new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0), metrics,
                    Optional.of(prepared.validation().snapshot()), prepared.configuration(), RunPublication.empty());
            RunFiles.save(runFile, checkpoint);
        }
        var resume = CliOptions.parse("resume", "--run", runFile.toString());
        try (var prepared = RunPreparation.open(resume)) {
            assertNotNull(prepared.validation());
            assertEquals(data, prepared.options().data());
            assertEquals(validation, prepared.options().validationData());
            assertEquals(start.runtimeOptions(), prepared.options().runtimeOptions());
            assertEquals("xla", prepared.configuration().get("runtime.provider"));
            assertNotEquals(runFile, prepared.options().checkpoint(), "resume must preserve its input checkpoint");
        }
        var inspect = CliOptions.parse("inspect", "--run", runFile.toString());
        var form = TuiForm.forArtifact("resume", inspect, ArtifactInspection.from(model, checkpoint, "saved"));
        assertEquals(data.toString(), form.fieldValue("data"));
        assertEquals(validation.toString(), form.fieldValue("validation-data"));
        assertEquals("metal", form.fieldValue("backend"));
        var editor = new ConfigurationEditor(new TuiForm("resume"));
        editor.form().value("run", runFile);
        assertEquals(data, editor.options().data(), "choosing only a checkpoint is sufficient");
        try (var overridden = RunPreparation.open(CliOptions.parse("resume", "--run", runFile.toString(), "--backend", "cpu"))) {
            assertEquals("cpu", overridden.options().runtimeOptions().deviceType());
        }
        form.value("epochs", "9");
        assertTrue(form.visibleNames().contains("epochs"));
        try (var extended = RunPreparation.open(form.options())) {
            assertEquals(9, extended.saved().options().epochs());
            assertEquals(9, extended.options().epochs());
            assertEquals("9", extended.configuration().get("original.epochs"));
            assertEquals(checkpoint.progress(), extended.saved().progress());
            assertEquals(checkpoint.source(), extended.saved().source());
            assertEquals(checkpoint.metrics(), extended.saved().metrics());
            assertEquals(checkpoint.options().monitor(), extended.saved().options().monitor());
        }
        form.value("epochs", "4");
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.open(form.options()));
        form.value("epochs", "");
        try (var unchanged = RunPreparation.open(form.options())) { assertEquals(5, unchanged.saved().options().epochs()); }
        assertEquals(5, RunFiles.load(runFile).options().epochs(), "opening Resume must not rewrite its input");
        Files.delete(validation);
        assertThrows(java.io.IOException.class, () -> RunPreparation.open(resume));
    }

    @Test void savedProviderRoundTripsAndPreProviderConfigurationsExplicitlyMigrateToXla() throws Exception {
        Path data = batches("provider.batch", 1);
        var model = model(descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), Map.of());
        Path modelFile = directory.resolve("provider.synmodel"), runFile = directory.resolve("provider-run.synmodel");
        Artifacts.save(modelFile, model);
        for (String provider : List.of("xla", "iree")) {
            var start = CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(),
                    "--epochs", "2", "--runtime", provider, "--backend", "metal");
            try (var prepared = RunPreparation.open(start)) {
                assertEquals(provider, prepared.configuration().get("runtime.provider"));
                var checkpoint = new RunCheckpoint(model, prepared.runOptions(), prepared.source().snapshot(),
                        new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0), RunMetrics.trainingOnly(),
                        Optional.empty(), prepared.configuration(), RunPublication.empty());
                RunFiles.save(runFile, checkpoint);
            }
            var restored = TrainingConfiguration.resolve(CliOptions.parse("resume", "--run", runFile.toString()));
            assertEquals(start.runtimeOptions(), restored.runtimeOptions());
            assertEquals(provider, new TuiForm("resume", restored).fieldValue("runtime"));
        }
        var saved = RunFiles.load(runFile);
        var legacy = new java.util.TreeMap<>(saved.configuration());
        legacy.remove("runtime.provider");
        legacy.put("runtime.device", "0");
        legacy.put("runtime.allocator", "bfc");
        legacy.put("runtime.memory-fraction", "0.4");
        legacy.put("runtime.preallocate", "true");
        var checkpoint = new RunCheckpoint(saved.model(), saved.options(), saved.source(), saved.progress(),
                saved.metrics(), saved.validationSource(), legacy, RunPublication.empty());
        var migrated = TrainingConfiguration.resolve(CliOptions.parse("resume", "--run", runFile.toString()), checkpoint);
        assertEquals("xla", migrated.runtimeOptions().provider());
        assertEquals("metal", migrated.runtimeOptions().deviceType());
        assertEquals(Map.of("allocator", "bfc", "memory-fraction", "0.4", "preallocate", "true"),
                migrated.runtimeOptions().options());
        legacy.put("runtime.provider", "iree");
        assertThrows(IllegalArgumentException.class, () -> TrainingConfiguration.resolve(
                CliOptions.parse("resume", "--run", runFile.toString()), saved.withConfiguration(legacy)));
        legacy.remove("runtime.provider");
        legacy.remove("runtime.allocator");
        legacy.remove("runtime.memory-fraction");
        legacy.remove("runtime.preallocate");
        legacy.put("runtime.backend", "cpu");
        legacy.put("runtime.cpu-device-count", "3");
        legacy.put("runtime.device", "2");
        var cpu = TrainingConfiguration.resolve(CliOptions.parse("resume", "--run", runFile.toString()),
                saved.withConfiguration(legacy)).runtimeOptions();
        assertEquals("xla", cpu.provider());
        assertEquals("cpu", cpu.deviceType());
        assertEquals(2, cpu.deviceOrdinal());
        assertEquals(Map.of("cpu-device-count", "3"), cpu.options());
    }

    @Test void rejectsDifferentSavedContentAndProgressCold() throws Exception {
        Path data = batches("source.batch", 1), different = batches("different.batch", 2);
        var model = model(descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)), Map.of());
        BatchSourceState cursor;
        try (var source = BatchFiles.open(data)) { cursor = source.snapshot(); }
        Path run = directory.resolve("resume.synmodel");
        RunFiles.save(run, new RunCheckpoint(model, RunOptions.epochs(2), cursor,
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0)));
        byte[] original = Files.readAllBytes(different);
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.open(CliOptions.parse(
                "check", "--run", run.toString(), "--data", different.toString())));
        assertArrayEquals(original, Files.readAllBytes(different));
        byte[] verified = Files.readAllBytes(run);
        var invalid = new RunCheckpoint(model, RunOptions.epochs(2), cursor,
                new RunProgress(1, 0, 0, OptionalDouble.empty(), 0, 0));
        assertThrows(IOException.class, () -> RunFiles.save(run, invalid));
        assertArrayEquals(verified, Files.readAllBytes(run), "An invalid save must not replace the admitted run");
        try (var prepared = RunPreparation.open(CliOptions.parse(
                "check", "--run", run.toString(), "--data", data.toString()))) {
            assertEquals(cursor, prepared.source().snapshot());
        }
    }

    @Test void guardsResolvedPipelineManifestsAndSamplesBeforeCompilation() throws Exception {
        Path sample = Files.writeString(directory.resolve("sample.txt"), "3");
        Path manifest = Files.writeString(directory.resolve("rows.tsv"), "sample.txt\t0\n");
        Path config = Files.writeString(directory.resolve("pipeline.properties"),
                "reader=numeric\nmanifest=rows.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\n"
                + "target.dtype=FLOAT64\ntarget.shape=1\nnumeric.dtype=FLOAT64\nnumeric.shape=1\n");
        Path artifact = directory.resolve("model.synmodel");
        Artifacts.save(artifact, model(descriptor(Shape.of(1, 1)), descriptor(Shape.of(1, 1)),
                descriptor(Shape.of(1, 1)), Map.of()));
        byte[] manifestBefore = Files.readAllBytes(manifest), sampleBefore = Files.readAllBytes(sample);
        for (Path protectedPath : List.of(manifest, sample)) {
            var options = CliOptions.parse("train", "--model", artifact.toString(), "--pipeline", config.toString(),
                    "--epochs", "1", "--checkpoint", protectedPath.toString());
            assertThrows(IllegalArgumentException.class, () -> RunPreparation.open(options));
        }
        try (var prepared = RunPreparation.open(CliOptions.parse("train", "--model", artifact.toString(),
                "--pipeline", config.toString(), "--epochs", "1"))) {
            assertTrue(prepared.protectedInputs().containsAll(List.of(artifact, config, manifest, sample)));
            assertEquals(0, prepared.source().snapshot().position());
        }
        assertArrayEquals(manifestBefore, Files.readAllBytes(manifest));
        assertArrayEquals(sampleBefore, Files.readAllBytes(sample));
    }

    @Test void rejectsUnsupportedAccumulationAndUnknownValidationMetricCold() throws Exception {
        Path data = batches("data.batch", 1), artifact = directory.resolve("model.synmodel");
        Artifacts.save(artifact, model(descriptor(Shape.of(2, 1)), descriptor(Shape.of(2, 1)),
                descriptor(Shape.of(2, 1)), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.open(CliOptions.parse("train", "--model",
                artifact.toString(), "--data", data.toString(), "--epochs", "1", "--accumulation-steps", "2")));
        assertThrows(IllegalArgumentException.class, () -> RunPreparation.open(CliOptions.parse("train", "--model",
                artifact.toString(), "--data", data.toString(), "--epochs", "1", "--validation-data", data.toString(),
                "--monitor", "not-captured")));
    }

    private Path batches(String name, double first) throws Exception {
        Path path = directory.resolve(name);
        BatchFiles.save(path, List.of(batch(first), batch(first + 1)));
        return path;
    }

    private static TrainingBatch batch(double first) {
        return new TrainingBatch(List.of(HostValue.doubles(Shape.of(2, 1), first, first + 1),
                HostValue.doubles(Shape.of(2, 1), 0, 1)), 2);
    }

    private static TensorDescriptor descriptor(Shape shape) { return new TensorDescriptor(DataType.FLOAT64, shape); }

    private static ModelArtifact model(TensorDescriptor feature, TensorDescriptor target, TensorDescriptor evaluationTarget,
                                       Map<Dimension, Long> dimensions) {
        var weight = new StateEntry("weight", StateRole.PARAMETER, descriptor(Shape.scalar()));
        var count = new StateEntry("count", StateRole.BUFFER, new TensorDescriptor(DataType.INT64, Shape.scalar()));
        var schema = new StateSchema(List.of(weight, count));
        var parameter = Tensor.input(weight.descriptor());
        var request = new TrainingRequest(parameter.mul(parameter), List.of(Tensor.input(feature), Tensor.input(target)),
                schema, Map.of("weight", parameter, "count", Tensor.input(count.descriptor())), List.of("weight"));
        var step = TrainingStep.capture(request, new Sgd(0.03));
        var inference = graph(feature, target, schema, false);
        var evaluation = new EvaluationProgram(graph(feature, evaluationTarget, schema, true), List.of("loss"));
        var initial = StateSnapshot.of(schema, Map.of("weight", ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(7.125).array(),
                "count", ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(1).array()));
        return new ModelArtifact(new ModelProgram(inference, Optional.of(step), dimensions, Optional.of(evaluation)),
                step.initialState(initial));
    }

    private static StatefulGraph graph(TensorDescriptor feature, TensorDescriptor target, StateSchema schema, boolean evaluation) {
        // State ports are deliberately interleaved; canonical schema order is count, weight, not input order.
        var values = List.of(new GraphValue(new ValueId(0), feature),
                new GraphValue(new ValueId(1), schema.entry("weight").descriptor()),
                new GraphValue(new ValueId(2), target),
                new GraphValue(new ValueId(3), schema.entry("count").descriptor()));
        var outputs = evaluation ? List.of(new ValueId(1), new ValueId(3)) : List.of(new ValueId(1));
        var graph = new Graph(values, List.of(), values.stream().map(GraphValue::id).toList(), outputs);
        return new StatefulGraph(new CapturedGraph(graph, outputs, List.of()), schema,
                List.of(new StateBinding(3, OptionalInt.empty()), new StateBinding(1, OptionalInt.empty())), outputs.size());
    }

    private static final class MetadataSource implements BatchSource {
        private final List<List<TensorDescriptor>> signatures;
        private final BatchSourceState state = new BatchSourceState("metadata", "unchanged", 0, 0, new byte[0]);
        MetadataSource(List<List<TensorDescriptor>> signatures) { this.signatures = signatures; }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return signatures; }
        @Override public long batchesPerEpoch() { return 2; }
        @Override public long examplesPerEpoch() { return 4; }
        @Override public BatchSourceState snapshot() { return state; }
        @Override public TrainingBatch peek() { throw new AssertionError("Preflight must not decode a batch"); }
        @Override public void advance() { throw new AssertionError("Preflight must not acknowledge a batch"); }
        @Override public void nextEpoch() { throw new AssertionError("Preflight must not advance epochs"); }
        @Override public void restore(BatchSourceState ignored) { throw new AssertionError("Preflight must not restore cursors"); }
        @Override public void close() {}
    }
}
