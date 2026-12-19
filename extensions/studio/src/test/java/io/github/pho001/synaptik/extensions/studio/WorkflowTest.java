package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.RuntimeOptimization;
import io.github.pho001.synaptik.execution.TrainingSession;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import static org.junit.jupiter.api.Assertions.*;

class WorkflowTest {
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void preparesRuntimeReshapeFromDescriptorsAndChecksSizesDuringEvaluation(String provider) throws Exception {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var sum = RuntimeShapeOps.reshape(values, sizes, false).sum();
        var evaluation = StateCapture.capture(CaptureRequest.forward(List.of(sum, Tensor.scalar(ScalarValue.int64(1))))
                .withInputs(List.of(values, sizes)), new StateSchema(List.of()), Map.of(), Map.of());
        var base = ExperimentFixture.model();
        Path model = directory.resolve("reshape.synmodel");
        Artifacts.save(model, new ModelArtifact(new ModelProgram(base.program().inference(), base.program().training(),
                Map.of(), Optional.of(new EvaluationProgram(evaluation, List.of("sum")))), base.state()));

        Path training = ExperimentFixture.batches(directory.resolve("training.synbatches"), 1);
        Path validation = directory.resolve("validation.synbatches");
        var options = CliOptions.parse("check", "--model", model.toString(), "--data", training.toString(),
                "--validation-data", validation.toString());
        var data = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        BatchFiles.save(validation, List.of(
                new TrainingBatch(List.of(data, HostValue.longs(Shape.of(2), 2, 2)), 1),
                new TrainingBatch(List.of(data, HostValue.longs(Shape.of(2), 3, 2)), 1)));
        try (var prepared = RunPreparation.open(options)) {
            var source = prepared.validation();
            assertEquals(0, prepared.source().snapshot().position());
            assertEquals(0, source.snapshot().position());
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(prepared.model()).compileTraining()) {
                assertEquals(10f, evaluateSum(runtime, session, source.peek()));
                source.advance();
                var invalid = source.peek();
                var failure = assertThrows(IllegalArgumentException.class, () -> evaluateSum(runtime, session, invalid));
                assertTrue(failure.getMessage().contains("reshape element count mismatch"), failure::getMessage);
            }
        }
    }

    private static float evaluateSum(DeviceRuntime runtime, TrainingSession session, TrainingBatch batch) {
        var values = batch.inputs().getFirst();
        var sizes = batch.inputs().getLast();
        try (var data = runtime.upload(values.descriptor(), values.data());
             var shape = runtime.upload(sizes.descriptor(), sizes.data());
             var result = session.evaluate(List.of(data, shape))) {
            var total = result.outputs().getFirst();
            return HostValue.copyOf(total.descriptor(), total.toHost()).toFloatArray()[0];
        }
    }

    @Test void predictsWithTheMigratedV14ImageArtifactAndOriginalV2Batch() throws Exception {
        // Unmodified files from the original V14 Studio image-decoder run.
        var archivalModel = Path.of(getClass().getResource("/legacy/image-v14.synmodel").toURI());
        var model = directory.resolve("image.synmodel");
        var data = Path.of(getClass().getResource("/legacy/image-v14-input.synbatches").toURI());
        var reference = Path.of(getClass().getResource("/legacy/image-v14-prediction.synbatches").toURI());
        assertThrows(IOException.class, () -> ArtifactInspection.open(archivalModel));
        ArtifactMigration.migrate(archivalModel, model);
        assertTrue(Artifacts.load(model).program().structuredInference().isPresent());
        for (var provider : List.of("xla", "iree")) {
            var output = directory.resolve(provider + "-historical-image.synbatches");
            var prediction = complete(CliOptions.parse("predict", "--model", model.toString(), "--data", data.toString(),
                    "--output", output.toString(), "--runtime", provider, "--backend", "cpu"));
            assertEquals(0, prediction.exitCode(), prediction.status());
            try (var expected = BatchFiles.open(reference); var actual = BatchFiles.open(output)) {
                assertEquals(expected.batchesPerEpoch(), actual.batchesPerEpoch(), provider);
                var saved = expected.peek().inputs().getFirst();
                var produced = actual.peek().inputs().getFirst();
                assertEquals(Shape.of(32, 32, 3), produced.descriptor().shape(), provider);
                assertEquals(saved.descriptor(), produced.descriptor(), provider);
                assertArrayEquals(saved.toByteArray(), produced.toByteArray(), provider);
                actual.advance();
                assertNull(actual.peek(), provider);
            }
        }
    }

    @Test void importedOnnxPredictsUsingTheBatchSizeOfEachInputFile() throws Exception {
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(1)));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input.mul(ScalarValue.float32(2)))).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of("input_layer"), List.of("result"));
        var onnx = directory.resolve("dynamic.onnx");
        Onnx.write(onnx, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var saved = directory.resolve("imported.synmodel");
        Artifacts.save(saved, Onnx.read(onnx));

        for (float[] values : List.of(new float[] {2}, new float[] {2, -3, 4})) {
            int batch = values.length;
            var shape = Shape.of(batch, 1);
            var data = directory.resolve("inputs-" + batch + ".synbatches");
            var output = directory.resolve("predictions-" + batch + ".synbatches");
            BatchFiles.save(data, List.of(new TrainingBatch(List.of(HostValue.floats(shape, values)), batch)));
            var prediction = complete(CliOptions.parse("predict", "--model", saved.toString(), "--data", data.toString(),
                    "--output", output.toString(), "--runtime", "xla", "--backend", "cpu"));
            assertEquals(0, prediction.exitCode(), prediction.status());
            for (int i = 0; i < batch; i++) values[i] *= 2;
            try (var results = BatchFiles.open(output)) {
                assertEquals(shape, results.inputSignatures().getFirst().getFirst().shape());
                assertArrayEquals(HostValue.floats(shape, values).toByteArray(), results.peek().inputs().getFirst().toByteArray());
            }
        }

        var data = directory.resolve("variable-inputs.synbatches");
        var output = directory.resolve("variable-predictions.synbatches");
        var small = new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 1), -2)), 1);
        var large = new TrainingBatch(List.of(HostValue.floats(Shape.of(2, 1), 2, 3)), 2);
        BatchFiles.writeVariable(data, 2, List.of(small, large));
        var options = CliOptions.parse("predict", "--model", saved.toString(), "--data", data.toString(),
                "--output", output.toString(), "--runtime", "xla", "--backend", "cpu");
        var prediction = complete(options);
        assertEquals(0, prediction.exitCode(), prediction.status());
        try (var results = BatchFiles.open(output)) {
            assertEquals(List.of(List.of(small.inputs().getFirst().descriptor()), List.of(large.inputs().getFirst().descriptor())),
                    results.inputSignatures());
            assertEquals(Shape.of(1, 1), results.peek().inputs().getFirst().descriptor().shape());
            assertArrayEquals(new float[]{-4}, results.peek().inputs().getFirst().toFloatArray());
            results.advance();
            assertEquals(Shape.of(2, 1), results.peek().inputs().getFirst().descriptor().shape());
            assertArrayEquals(new float[]{4, 6}, results.peek().inputs().getFirst().toFloatArray());
        }

        byte[] published = Files.readAllBytes(output);
        BatchFiles.writeVariable(data, 2, List.of(small, new TrainingBatch(List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4)), 2)));
        assertTrue(DataPreview.loadPrediction(options).schema().stream()
                .anyMatch(line -> line.startsWith("Error: Prediction data must match inference inputs")
                        && line.contains("Prediction signature 1")));
        var rejected = complete(options);
        assertEquals(2, rejected.exitCode(), rejected.status());
        assertEquals(new PredictionProgress(0, 2, 0, 3, false), rejected.prediction());
        assertArrayEquals(published, Files.readAllBytes(output));
    }

    @Test void interactivePredictionExportsTheOriginalSymbolicModelDeclaration() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(1));
        var declaration = new TensorDescriptor(DataType.FLOAT32, shape);
        var model = directory.resolve("symbolic.synmodel");
        var exported = directory.resolve("exported.synmodel");
        Artifacts.save(model, ModelRevision.createNative(List.of(declaration), PrecisionPolicy.FLOAT32).build(true).artifact());
        var opened = ArtifactInspection.open(model);
        var settings = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.OFF, 1, false);
        var device = new InteractiveInference.Device(RuntimeConfiguration.cpu("xla"), settings, Map.of());
        var example = HostValue.floats(Shape.of(3, 1), 2, -3, 4);
        var prediction = InteractiveInference.infer(opened, device, example, 3, "symbolic export",
                () -> false, ignored -> {}, session -> {
                    var result = session.run(List.of(example)).getFirst();
                    session.save(exported);
                    return result;
                });
        assertArrayEquals(example.toFloatArray(), prediction.toFloatArray());

        var reopened = Artifacts.load(exported);
        assertEquals(List.of(new ValueType.Tensor(declaration)), reopened.program().inputTypes());
        Execution.validateInputs(reopened.program(), Execution.Phase.INFERENCE,
                List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1))));
        var revision = ModelRevision.open(reopened);
        assertTrue(revision.authoredSource().isPresent());
        assertEquals(List.of(declaration), revision.definition().layer().inputs());
    }

    @Test void predictsDensePortsOfStructuredGraphAndPublishesEachActualOutputShape() throws Exception {
        var size = DimensionExpressions.unknown(0, Optional.empty());
        var tensor = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(size)));
        var a = new StructuredGraph.Port("a", tensor);
        var b = new StructuredGraph.Port("b", tensor);
        var sequence = new StructuredGraph.Port("sequence", new ValueType.Sequence(tensor));
        var result = new StructuredGraph.Port("result", tensor);
        var block = new StructuredGraph.Block(List.of(a, b), List.of(
                new StructuredGraph.Builtin(StructuredGraph.Kind.SEQUENCE_CONSTRUCT, List.of("a", "b"), List.of(sequence), 0, false),
                new StructuredGraph.Builtin(StructuredGraph.Kind.CONCAT_FROM_SEQUENCE, List.of("sequence"), List.of(result), 0, false)),
                List.of(result));
        var schema = new StateSchema(List.of());
        var program = ModelProgram.structured(new StructuredGraph(block, schema)).withPortNames(List.of("a", "b"), List.of("result"));
        var source = directory.resolve("sequence.onnx");
        Onnx.write(source, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var saved = directory.resolve("sequence.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var data = directory.resolve("inputs.synbatches");
        var output = directory.resolve("outputs.synbatches");
        var first = new TrainingBatch(List.of(HostValue.floats(Shape.of(2), 1, 2), HostValue.floats(Shape.of(1), 3)), 1);
        var second = new TrainingBatch(List.of(HostValue.floats(Shape.of(1), 4), HostValue.floats(Shape.of(1), 5)), 1);
        BatchFiles.writeVariable(data, 2, List.of(first, second));
        var predicted = complete(CliOptions.parse("predict", "--model", saved.toString(), "--data", data.toString(),
                "--output", output.toString(), "--runtime", "iree", "--backend", "cpu"));
        assertEquals(0, predicted.exitCode(), predicted.status());
        try (var batches = BatchFiles.open(output)) {
            var firstResult = batches.peek().inputs().getFirst();
            assertEquals(Shape.of(3), firstResult.descriptor().shape());
            assertArrayEquals(new float[]{1, 2, 3}, firstResult.toFloatArray());
            batches.advance();
            var secondResult = batches.peek().inputs().getFirst();
            assertEquals(Shape.of(2), secondResult.descriptor().shape());
            assertArrayEquals(new float[]{4, 5}, secondResult.toFloatArray());
        }
    }

    @Test void densePredictionDirectsCompositeInputsAndOutputsToRunValues() {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var tensor = new ValueType.Tensor(descriptor);
        var input = new StructuredGraph.Port("input", tensor);
        var sequence = new StructuredGraph.Port("sequence", new ValueType.Sequence(tensor));
        var schema = new StateSchema(List.of());
        var compositeInput = new StructuredGraph.Block(List.of(sequence), List.of(), List.of(sequence));
        var compositeOutput = new StructuredGraph.Block(List.of(input), List.of(
                new StructuredGraph.Builtin(StructuredGraph.Kind.SEQUENCE_CONSTRUCT, List.of("input"), List.of(sequence), 0, false)),
                List.of(sequence));
        for (var block : List.of(compositeInput, compositeOutput)) {
            var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(block, schema)),
                    StateSnapshot.of(schema, Map.of()));
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> Workflow.checkPredictionSignatures(model, List.of(List.of(descriptor))));
            assertTrue(failure.getMessage().contains("runValues"), failure::getMessage);
        }
    }

    @Test void predictsValueDependentReshapesAsVariableBatchesDespiteIdenticalInputSignatures() throws Exception {
        predictsReshapeBatches(false, "synaptik.variable-batches.v2.splitmix64.v1", List.of(
                HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4),
                HostValue.floats(Shape.of(1, 4), 5, 6, 7, 8)));
    }

    @Test void predictsScalarResultsOfValueDependentReshapesAsFixedBatches() throws Exception {
        predictsReshapeBatches(true, "synaptik.fixed-batches.v1.splitmix64.v1", List.of(
                HostValue.floats(Shape.scalar(), 10),
                HostValue.floats(Shape.scalar(), 26)));
    }

    @Test void writesFixedPredictionWhenOnlyAnUnrelatedInputChangesShape() throws Exception {
        var bound = new DynamicDimension("N");
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.multiply(bound, 2)));
        var y = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("M")));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(x.add(y.sum()))).withInputs(List.of(x, y)),
                schema, Map.of(), Map.of());
        var model = directory.resolve("saved-binding.synmodel");
        Artifacts.save(model, new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(bound, 2L)),
                StateSnapshot.of(schema, Map.of())));

        var data = directory.resolve("saved-binding-inputs.synbatches");
        var output = directory.resolve("saved-binding-prediction.synbatches");
        var xValue = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        BatchFiles.writeVariable(data, 2, List.of(
                new TrainingBatch(List.of(xValue, HostValue.floats(Shape.of(1), 2)), 1),
                new TrainingBatch(List.of(xValue, HostValue.floats(Shape.of(2), 3, 4)), 1)));
        var prediction = complete(CliOptions.parse("predict", "--model", model.toString(), "--data", data.toString(),
                "--output", output.toString(), "--runtime", "xla", "--backend", "cpu"));
        assertEquals(0, prediction.exitCode(), prediction.status());
        try (var results = BatchFiles.open(output)) {
            assertEquals("synaptik.fixed-batches.v1.splitmix64.v1", results.snapshot().kind());
            var first = results.peek().inputs().getFirst();
            assertEquals(xValue.descriptor(), first.descriptor());
            assertArrayEquals(new float[]{3, 4, 5, 6}, first.toFloatArray());
            results.advance();
            var second = results.peek().inputs().getFirst();
            assertEquals(xValue.descriptor(), second.descriptor());
            assertArrayEquals(new float[]{8, 9, 10, 11}, second.toFloatArray());
        }
    }

    private void predictsReshapeBatches(boolean reduce, String fileKind, List<HostValue> expected) throws Exception {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var reshaped = RuntimeShapeOps.reshape(values, sizes, false);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(reduce ? reshaped.sum() : reshaped))
                .withInputs(List.of(values, sizes)), schema, Map.of(), Map.of());
        var model = directory.resolve("reshape.synmodel");
        Artifacts.save(model, new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of())));

        var data = directory.resolve("reshape-inputs.synbatches");
        var output = directory.resolve("reshape-predictions.synbatches");
        BatchFiles.save(data, List.of(
                new TrainingBatch(List.of(HostValue.floats(Shape.of(4), 1, 2, 3, 4),
                        HostValue.longs(Shape.of(2), 2, 2)), 1),
                new TrainingBatch(List.of(HostValue.floats(Shape.of(4), 5, 6, 7, 8),
                        HostValue.longs(Shape.of(2), 1, 4)), 1)));
        var prediction = complete(CliOptions.parse("predict", "--model", model.toString(), "--data", data.toString(),
                "--output", output.toString(), "--runtime", "xla", "--backend", "cpu"));
        assertEquals(0, prediction.exitCode(), prediction.status());
        assertEquals(new PredictionProgress(2, 2, 2, 2, true), prediction.prediction());
        try (var results = BatchFiles.open(output)) {
            assertEquals(fileKind, results.snapshot().kind());
            for (var value : expected) {
                var batch = results.peek();
                assertEquals(1, batch.examples());
                assertEquals(1, batch.inputs().size());
                var actual = batch.inputs().getFirst();
                assertEquals(value.descriptor(), actual.descriptor());
                assertArrayEquals(value.toByteArray(), actual.toByteArray());
                results.advance();
            }
            assertNull(results.peek());
        }
    }

    @Test void predictsWithAxesSuppliedByTheBatchFile() throws Exception {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var axes = Tensor.input(DataType.INT64, Shape.of(1));
        var dynamic = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()),
                DimensionExpressions.unknown(0, Optional.empty()));
        var computed = axes.add(ScalarValue.int64(1));
        var sums = new TensorProducer(new Operation.SumWithAxes(dynamic, true, false), List.of(values, computed)).output(0);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(sums)).withInputs(List.of(values, axes)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of("values", "axes"), List.of("sums"));
        var source = directory.resolve("axes.onnx");
        Onnx.write(source, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var saved = directory.resolve("axes.synmodel");
        Artifacts.save(saved, Onnx.read(source));

        var data = directory.resolve("axes-inputs.synbatches");
        var output = directory.resolve("axes-predictions.synbatches");
        var input = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var rows = new TrainingBatch(List.of(input, HostValue.longs(Shape.of(1), -2)), 2);
        var columns = new TrainingBatch(List.of(input, HostValue.longs(Shape.of(1), -3)), 2);
        BatchFiles.save(data, List.of(rows, columns));
        var options = CliOptions.parse("predict", "--model", saved.toString(), "--data", data.toString(),
                "--output", output.toString(), "--runtime", "xla", "--backend", "cpu");
        var prediction = complete(options);
        assertEquals(0, prediction.exitCode(), prediction.status());
        try (var results = BatchFiles.open(output)) {
            assertEquals(2, results.inputSignatures().size());
            assertEquals(Shape.of(2, 1), results.inputSignatures().getFirst().getFirst().shape());
            assertArrayEquals(new float[]{6, 15}, results.peek().inputs().getFirst().toFloatArray());
            results.advance();
            assertEquals(Shape.of(1, 3), results.peek().inputs().getFirst().descriptor().shape());
            assertArrayEquals(new float[]{5, 7, 9}, results.peek().inputs().getFirst().toFloatArray());
        }
        assertEquals(new PredictionProgress(2, 2, 4, 4, true), prediction.prediction());

        byte[] published = Files.readAllBytes(output);
        var invalid = new TrainingBatch(List.of(input, HostValue.longs(Shape.of(1), 5)), 2);
        BatchFiles.save(data, List.of(rows, invalid));
        var rejected = complete(options);
        assertNotEquals(0, rejected.exitCode(), rejected.status());
        assertEquals(new PredictionProgress(1, 2, 2, 4, false), rejected.prediction());
        assertArrayEquals(published, Files.readAllBytes(output));
    }

    @Test void predictsScalarAndMatrixResultsInTheSameBatchFile() throws Exception {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        var extents = Tensor.input(DataType.INT64, Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
        var result = new TensorProducer(new Operation.ReshapeFromShape(Shape.unranked(), false), List.of(values, extents)).output(0);
        var schema = new StateSchema(List.of());
        var artifact = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(values, extents)),
                schema, Map.of(), Map.of());
        var model = directory.resolve("ranks.synmodel");
        Artifacts.save(model, new ModelArtifact(new ModelProgram(artifact, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of())));

        var data = directory.resolve("rank-inputs.synbatches");
        var output = directory.resolve("rank-predictions.synbatches");
        var input = HostValue.floats(Shape.of(1, 1), 7);
        var scalar = new TrainingBatch(List.of(input, HostValue.longs(Shape.of(0))), 1);
        var matrix = new TrainingBatch(List.of(input, HostValue.longs(Shape.of(2), 1, 1)), 1);
        BatchFiles.writeVariable(data, 2, List.of(scalar, matrix));
        var prediction = complete(CliOptions.parse("predict", "--model", model.toString(), "--data", data.toString(),
                "--output", output.toString(), "--runtime", "xla", "--backend", "cpu"));
        assertEquals(0, prediction.exitCode(), prediction.status());
        try (var results = BatchFiles.open(output)) {
            for (var shape : List.of(Shape.scalar(), Shape.of(1, 1))) {
                var batch = results.peek();
                assertEquals(shape, batch.inputs().getFirst().descriptor().shape());
                assertArrayEquals(input.toFloatArray(), batch.inputs().getFirst().toFloatArray());
                results.advance();
            }
        }
    }

    @Test void predictionCannotReplaceTheActiveArtifactOfAnExperiment() throws Exception {
        Path experiment = Files.createDirectory(directory.resolve("experiment"));
        Files.writeString(experiment.resolve(Experiment.FILE), "studio.experiment=1\nactive=model.synmodel\n");
        Path model = experiment.resolve("model.synmodel");
        Artifacts.save(model, ExperimentFixture.model());
        byte[] original = Files.readAllBytes(model);
        Path data = directory.resolve("inputs.synbatches");
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(HostValue.doubles(Shape.of(1, 1), 7)), 1)));

        var prediction = complete(CliOptions.parse("predict", "--model", experiment.toString(),
                "--data", data.toString(), "--output", model.toString(), "--headless"));

        assertNotEquals(0, prediction.exitCode());
        assertTrue(prediction.status().contains("overwrite"), prediction.status());
        assertArrayEquals(original, Files.readAllBytes(model));
    }

    @Test void modelExportKeepsAnExperimentFilePublishedAfterPreflight() throws Exception {
        Path experiment = Files.createDirectory(directory.resolve("experiment"));
        Path model = experiment.resolve("model.synmodel"), export = experiment.resolve("export.synmodel");
        Files.writeString(experiment.resolve(Experiment.FILE), "studio.experiment=1\nactive=model.synmodel\nid=review\n");
        Artifacts.save(model, ExperimentFixture.model());
        Path data = ExperimentFixture.batches(directory.resolve("training.synbatches"), 3);
        var training = new Workflow(CliOptions.parse("train", "--model", model.toString(), "--data", data.toString(),
                "--epochs", "1", "--save-model", export.toString()), true);
        training.start();
        try {
            await(() -> training.ready() || training.done());
            assertTrue(training.ready(), training.status());
            Files.writeString(export, "Published by another process");
            training.confirmStart();
            await(training::done);
            assertEquals(RunPhase.COMPLETED, training.snapshot().phase());
            assertEquals(RunExport.Status.FAILED, training.automaticExports().getFirst().status());
            assertEquals("Published by another process", Files.readString(export));
        } finally {
            training.stop();
            training.awaitCleanup();
        }
    }

    @Test void pausedWorkerSavesExactRunAndPredictionStreamsActualValues() throws Exception {
        Path modelFile = directory.resolve("model.synmodel");
        Path trainData = directory.resolve("training");
        Path predictData = directory.resolve("inputs");
        Path predictions = directory.resolve("outputs");
        Path checkpoint = directory.resolve("run.synmodel");
        Path restart = directory.resolve("restart.synmodel");
        var model = Model.builder().input(DataType.FLOAT64, 1, 1)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        var initial = model.initialState(Map.of(model.parameters().getFirst(),
                HostValue.doubles(Shape.of(1, 1), 2).toByteArray()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var session = Execution.on(runtime).training(model).initialState(initial)
                     .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                     .optimizer(new Sgd(.01)).compile()) {
            session.save(modelFile);
        }
        var input = HostValue.doubles(Shape.of(1, 1), 3);
        var target = HostValue.doubles(Shape.of(1, 1), 0);
        BatchFiles.save(trainData, List.of(new TrainingBatch(List.of(input, target), 1)));
        BatchFiles.save(predictData, List.of(new TrainingBatch(List.of(input), 1), new TrainingBatch(List.of(input), 1)));
        var selectedTarget = RuntimeConfiguration.cpu("xla").option("cpu-device-count", "2").device(1);
        Workflow training = new Workflow(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--epochs", "2", "--start-paused", "--checkpoint", checkpoint.toString()).withRuntimeOptions(selectedTarget));
        training.start();
        try {
            await(() -> training.snapshot() != null && training.snapshot().phase() == RunPhase.PAUSED);
            assertEquals(0, training.snapshot().progress().completedBatches());
            assertTrue(training.details().stream().anyMatch(line -> line.startsWith("Actual backend/device: ") && line.contains(":1 (")));
            assertEquals(checkpoint, training.save('w').get(60, TimeUnit.SECONDS));
            assertEquals(0, RunFiles.load(checkpoint).progress().completedBatches());
            Files.copy(checkpoint, restart);
            training.resume();
            await(training::done);
            assertEquals(0, training.exitCode(), training.status());
            assertEquals(2, training.snapshot().progress().completedBatches());
            assertEquals(1, training.automaticExports().size());
            assertEquals(RunExport.Status.SAVED, training.automaticExports().getFirst().status());
            assertEquals(2, RunFiles.load(checkpoint).progress().completedBatches());
            assertTrue(training.save('w').isCompletedExceptionally());
        } finally { training.stop(); training.awaitCleanup(); }
        Path resumedModel = directory.resolve("resumed-model.synmodel");
        Workflow resumed = new Workflow(CliOptions.parse("resume", "--run", restart.toString(),
                "--save-model", resumedModel.toString()));
        resumed.start();
        try {
            await(resumed::done);
            assertEquals(0, resumed.exitCode(), resumed.status());
            assertTrue(resumed.details().stream().anyMatch(line -> line.startsWith("Actual backend/device: ") && line.contains(":1 (")));
            assertEquals(2, resumed.snapshot().progress().completedBatches());
            var expected = RunFiles.load(checkpoint).model().state();
            var actual = Artifacts.load(resumedModel).state();
            assertEquals(expected.schema(), actual.schema());
            for (var entry : expected.schema().entries()) assertEquals(-1, expected.data(entry.name()).mismatch(actual.data(entry.name())));
        } finally { resumed.stop(); resumed.awaitCleanup(); }

        Workflow stopped = new Workflow(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(), "--epochs", "2"));
        stopped.stop();
        stopped.start();
        try {
            await(stopped::done);
            assertEquals(0, stopped.exitCode(), stopped.status());
            assertNull(stopped.snapshot(), "stopping before optimization opens no native runtime or training telemetry");
        } finally { stopped.stop(); stopped.awaitCleanup(); }

        Workflow prediction = new Workflow(CliOptions.parse("predict", "--model", modelFile.toString(), "--data", predictData.toString(),
                "--output", predictions.toString()).withRuntimeOptions(selectedTarget));
        prediction.start();
        try {
            await(prediction::done);
            assertEquals(0, prediction.exitCode(), prediction.status());
            assertEquals(new PredictionProgress(2, 2, 2, 2, true), prediction.prediction());
            assertNotNull(prediction.inspection());
            assertTrue(prediction.details().stream().anyMatch(line -> line.startsWith("Actual backend/device: ") && line.contains(":1 (")));
        }
        finally { prediction.stop(); prediction.awaitCleanup(); }
        try (var output = BatchFiles.open(predictions)) {
            assertEquals(2, output.batchesPerEpoch());
            assertEquals(6, output.peek().inputs().getFirst().toDoubleArray()[0]);
            output.advance();
            assertEquals(6, output.peek().inputs().getFirst().toDoubleArray()[0]);
        }
        Workflow inspection = new Workflow(CliOptions.parse("inspect", "--model", modelFile.toString())
                .withRuntimeOptions(RuntimeConfiguration.metal("xla")));
        inspection.start();
        try {
            await(inspection::done);
            assertEquals(0, inspection.exitCode(), inspection.status());
            assertFalse(inspection.details().isEmpty());
            assertTrue(inspection.trace().isEmpty());
        } finally { inspection.stop(); inspection.awaitCleanup(); }

        Path rejected = directory.resolve("rejected-output");
        Workflow mismatch = new Workflow(CliOptions.parse("predict", "--model", modelFile.toString(), "--data", trainData.toString(), "--output", rejected.toString()));
        mismatch.start();
        try { await(mismatch::done); assertEquals(2, mismatch.exitCode()); assertFalse(Files.exists(rejected)); }
        finally { mismatch.stop(); mismatch.awaitCleanup(); }
        assertFalse(mismatch.prediction().published());

        Path partialRun = directory.resolve("partial.synmodel");
        Path blockedModel = Files.createDirectory(directory.resolve("blocked-model.synmodel"));
        Files.writeString(blockedModel.resolve("keep"), "keep");
        Workflow partialExport = complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--epochs", "1", "--checkpoint", partialRun.toString(), "--save-model", blockedModel.toString()));
        assertNotEquals(0, partialExport.exitCode());
        assertEquals(List.of(RunExport.Status.SAVED, RunExport.Status.FAILED),
                partialExport.automaticExports().stream().map(RunExport::status).toList());
        assertEquals(1, RunFiles.load(partialRun).progress().completedBatches());
        assertEquals("keep", Files.readString(blockedModel.resolve("keep")));

        Workflow unexpectedValidation = complete(CliOptions.parse("resume", "--run", restart.toString(), "--data", trainData.toString(),
                "--validation-data", trainData.toString()));
        assertEquals(2, unexpectedValidation.exitCode());
        Workflow unsupportedValidation = complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--validation-data", trainData.toString(), "--epochs", "1"));
        assertEquals(2, unsupportedValidation.exitCode());
    }

    @Test void failedInputCleansUpAndRejectsUnconfiguredSaves() {
        Workflow workflow = new Workflow(CliOptions.parse("inspect", "--model", directory.resolve("missing").toString()));
        assertTrue(workflow.save('w').isCompletedExceptionally());
        workflow.stop();
        workflow.start();
        workflow.awaitCleanup();
        assertTrue(workflow.done());
        assertNotEquals(0, workflow.exitCode());
    }

    @Test void validationWorkerPublishesWeightedReportsAndResumesTheSavedPlan() throws Exception {
        Path modelFile = directory.resolve("metrics-model.synmodel");
        Path trainData = directory.resolve("train");
        Path validationData = directory.resolve("validation");
        Path checkpoint = directory.resolve("metrics-run.synmodel");
        Path restart = directory.resolve("initial-run.synmodel");
        Path resumedCheckpoint = directory.resolve("resumed-run.synmodel");
        var model = Model.builder().input(DataType.FLOAT64, 2, 1)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        var initial = model.initialState(Map.of(model.parameters().getFirst(),
                HostValue.doubles(Shape.of(1, 1), 2).toByteArray()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var session = Execution.on(runtime).training(model).initialState(initial)
                     .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                     .metric("loss", (value, target) -> MetricValue.mean(value.sub(target).mul(value.sub(target)),
                             target.greaterThan(target.mul(0))))
                     .optimizer(new Sgd(.01)).compile()) {
            session.save(modelFile);
        }
        var zeros = HostValue.doubles(Shape.of(2, 1), 0, 0);
        BatchFiles.save(trainData, List.of(
                new TrainingBatch(List.of(zeros, HostValue.doubles(Shape.of(2, 1), 2, -1)), 2),
                new TrainingBatch(List.of(zeros, HostValue.doubles(Shape.of(2, 1), 4, 6)), 2)));
        BatchFiles.save(validationData, List.of(
                new TrainingBatch(List.of(zeros, HostValue.doubles(Shape.of(2, 1), 3, -1)), 2),
                new TrainingBatch(List.of(zeros, HostValue.doubles(Shape.of(2, 1), 5, 7)), 2)));

        Workflow training = new Workflow(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString(), "--epochs", "2", "--start-paused", "--checkpoint", checkpoint.toString()));
        training.start();
        try {
            await(() -> training.snapshot() != null && training.snapshot().phase() == RunPhase.PAUSED);
            var before = training.snapshot();
            assertEquals(RunStage.TRAINING, before.metrics().stage());
            assertEquals(0, before.metrics().training().observedBatches());
            assertEquals(checkpoint, training.save('w').get(60, TimeUnit.SECONDS));
            assertTrue(Files.isRegularFile(checkpoint));
            var saved = RunFiles.load(checkpoint);
            assertTrue(saved.validationSource().isPresent());
            assertEquals(before.metrics(), saved.metrics());
            Files.copy(checkpoint, restart);
            training.resume();
            await(training::done);
            assertEquals(0, training.exitCode(), training.status());
            var after = training.snapshot();
            assertEquals(RunPhase.COMPLETED, after.phase());
            assertEquals(RunStage.VALIDATION, after.metrics().stage());
            assertEquals(4, after.progress().completedBatches());
            assertEquals(0, before.metrics().training().observedBatches());
            assertTrue(before.metrics().lastEpoch().isEmpty());
            assertEquals(0, before.metrics().validation().orElseThrow().position());
            var epoch = after.metrics().lastEpoch().orElseThrow();
            assertEquals(1, epoch.epoch());
            assertEquals(2, epoch.training().observedBatches());
            assertEquals(List.of(new MetricTotal("loss", 56, 3)), epoch.training().totals());
            assertEquals(List.of(new MetricTotal("loss", 83, 3)), epoch.validation().orElseThrow().totals());
            assertEquals(56.0 / 3, epoch.training().totals().getFirst().value().orElseThrow());
            assertEquals(83.0 / 3, epoch.validation().orElseThrow().totals().getFirst().value().orElseThrow());
            assertEquals(28.5, epoch.trainingBatchMean().orElseThrow());
            assertEquals(2, after.metrics().validation().orElseThrow().position());
        } finally { training.stop(); training.awaitCleanup(); }

        Workflow resumed = complete(CliOptions.parse("resume", "--run", restart.toString(),
                "--checkpoint", resumedCheckpoint.toString()));
        assertEquals(0, resumed.exitCode(), resumed.status());
        assertEquals(training.snapshot().metrics().lastEpoch(), resumed.snapshot().metrics().lastEpoch());
        var expected = RunFiles.load(checkpoint).model().state();
        var actual = RunFiles.load(resumedCheckpoint).model().state();
        for (var entry : expected.schema().entries()) assertEquals(-1, expected.data(entry.name()).mismatch(actual.data(entry.name())));

        Path inputsOnly = directory.resolve("validation-without-labels");
        Path rejected = directory.resolve("rejected-checkpoint.synmodel");
        BatchFiles.save(inputsOnly, List.of(new TrainingBatch(List.of(zeros), 2)));
        Workflow mismatch = complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--validation-data", inputsOnly.toString(), "--epochs", "1", "--checkpoint", rejected.toString()));
        assertEquals(2, mismatch.exitCode());
        assertFalse(Files.exists(rejected));


        var output = new ByteArrayOutputStream();
        var error = new ByteArrayOutputStream();
        int code = SynaptikStudio.launch(new String[] {"train", "--model", modelFile.toString(), "--data", trainData.toString(),
                        "--validation-data", validationData.toString(), "--epochs", "1", "--headless"},
                new PrintStream(output, true, StandardCharsets.UTF_8), new PrintStream(error, true, StandardCharsets.UTF_8));
        assertEquals(0, code, error.toString(StandardCharsets.UTF_8));
        String report = output.toString(StandardCharsets.UTF_8);
        assertTrue(report.contains("Candidate comparison:"));
        assertTrue(report.contains("Actual backend/device: "));
        assertTrue(report.contains(RunStage.VALIDATION.toString()));
        assertTrue(report.contains("train_loss: 18.6667"));
        assertTrue(report.contains("val_loss: 27.6667"));
    }

    @Test void monitoredWorkerKeepsBestSeparateAndResumesSavedPatienceWithoutOverrides() throws Exception {
        Path modelFile = directory.resolve("monitor-model.synmodel");
        Path trainData = directory.resolve("monitor-train");
        Path validationData = directory.resolve("monitor-validation");
        Path bestFile = directory.resolve("best.synmodel");
        Path latestFile = directory.resolve("last-run.synmodel");
        Path lastModel = directory.resolve("last.synmodel");
        var model = Model.builder().input(DataType.FLOAT64, 1, 1)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        String parameter = model.parameters().getFirst();
        var initial = model.initialState(Map.of(parameter, HostValue.doubles(Shape.of(1, 1), 2).toByteArray()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var session = Execution.on(runtime).training(model).initialState(initial)
                     .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                     .metric("loss", (value, target) -> MetricValue.mean(value.sub(target).mul(value.sub(target))))
                     .optimizer(new Sgd(.1)).compile()) {
            session.save(modelFile);
        }
        var one = HostValue.doubles(Shape.of(1, 1), 1);
        BatchFiles.save(trainData, List.of(new TrainingBatch(List.of(one, HostValue.doubles(Shape.of(1, 1), 0)), 1)));
        BatchFiles.save(validationData, List.of(new TrainingBatch(List.of(one, HostValue.doubles(Shape.of(1, 1), 10)), 1)));

        Workflow training = complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString(), "--epochs", "6", "--monitor", "loss", "--patience", "2",
                "--runtime", "xla", "--backend", "cpu", "--best-checkpoint", bestFile.toString(), "--checkpoint", latestFile.toString(),
                "--save-model", lastModel.toString()));
        assertEquals(0, training.exitCode(), training.status());
        assertEquals(RunPhase.EARLY_STOPPED, training.snapshot().phase());
        assertEquals(3, training.snapshot().progress().completedBatches());
        var best = RunFiles.load(bestFile);
        var latest = RunFiles.load(latestFile);
        var policy = latest.options().monitor().orElseThrow();
        assertEquals(0, best.metrics().monitor().orElseThrow().badEpochs());
        assertEquals(0, best.metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
        assertEquals(2, latest.metrics().monitor().orElseThrow().badEpochs());
        assertEquals(2, latest.metrics().monitor().orElseThrow().lastEvaluatedEpoch());
        assertEquals(1.6, HostValue.copyOf(best.model().state().schema().entry(parameter).descriptor(),
                best.model().state().data(parameter)).toDoubleArray()[0], 1e-12);
        assertNotEquals(-1, best.model().state().data(parameter).mismatch(latest.model().state().data(parameter)));
        assertEquals(-1, latest.model().state().data(parameter).mismatch(Artifacts.load(lastModel).state().data(parameter)));
        byte[] bestBytes = Files.readAllBytes(bestFile);

        Path shortPlan = directory.resolve("short-plan.synmodel");
        RunFiles.save(shortPlan, new RunCheckpoint(best.model(), RunOptions.epochs(2).monitor(policy),
                best.source(), best.progress(), best.metrics(), best.validationSource()));
        Path halfwayFile = directory.resolve("halfway.synmodel");
        Workflow halfway = complete(CliOptions.parse("resume", "--run", shortPlan.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString(), "--checkpoint", halfwayFile.toString()));
        assertEquals(0, halfway.exitCode(), halfway.status());
        assertEquals(RunPhase.COMPLETED, halfway.snapshot().phase());
        assertEquals(1, halfway.snapshot().metrics().monitor().orElseThrow().badEpochs());
        var halfwayCheckpoint = RunFiles.load(halfwayFile);
        Path continuedPlan = directory.resolve("continued-plan.synmodel");
        RunFiles.save(continuedPlan, new RunCheckpoint(halfwayCheckpoint.model(), latest.options(),
                halfwayCheckpoint.source(), halfwayCheckpoint.progress(), halfwayCheckpoint.metrics(), halfwayCheckpoint.validationSource()));
        Path resumedFile = directory.resolve("resumed-last.synmodel");
        Workflow resumed = complete(CliOptions.parse("resume", "--run", continuedPlan.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString(), "--checkpoint", resumedFile.toString()));
        assertEquals(0, resumed.exitCode(), resumed.status());
        assertEquals(RunPhase.EARLY_STOPPED, resumed.snapshot().phase());
        assertEquals(latest.metrics().monitor(), resumed.snapshot().metrics().monitor());
        assertEquals(3, resumed.snapshot().progress().completedBatches());
        var resumedState = RunFiles.load(resumedFile).model().state();
        for (var entry : latest.model().state().schema().entries()) {
            assertEquals(-1, latest.model().state().data(entry.name()).mismatch(resumedState.data(entry.name())));
        }

        Path exhaustedFile = directory.resolve("exhausted-last.synmodel");
        Workflow exhausted = complete(CliOptions.parse("resume", "--run", latestFile.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString(), "--checkpoint", exhaustedFile.toString()));
        assertEquals(0, exhausted.exitCode(), exhausted.status());
        assertEquals(RunPhase.EARLY_STOPPED, exhausted.snapshot().phase());
        assertEquals(latest.metrics(), exhausted.snapshot().metrics());
        assertEquals(latest.progress().completedBatches(), exhausted.snapshot().progress().completedBatches());
        assertEquals(policy, exhausted.snapshot().options().monitor().orElseThrow());

        Workflow fromBest = complete(CliOptions.parse("resume", "--run", bestFile.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString()));
        assertEquals(0, fromBest.exitCode(), fromBest.status());
        assertEquals(RunPhase.EARLY_STOPPED, fromBest.snapshot().phase());
        assertEquals(latest.metrics().monitor(), fromBest.snapshot().metrics().monitor());
        assertArrayEquals(bestBytes, Files.readAllBytes(bestFile));

        Path aliasDirectory = Files.createSymbolicLink(directory.resolve("monitor-alias"), directory);
        Path aliasedBest = aliasDirectory.resolve(bestFile.getFileName());
        Path aliasResumeOutput = directory.resolve("alias-resumed.synmodel");
        Workflow fromBestAlias = complete(CliOptions.parse("resume", "--run", aliasedBest.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString(), "--checkpoint", aliasResumeOutput.toString()));
        assertEquals(0, fromBestAlias.exitCode(), fromBestAlias.status());
        assertEquals(latest.metrics().monitor(), RunFiles.load(aliasResumeOutput).metrics().monitor());
        assertArrayEquals(bestBytes, Files.readAllBytes(bestFile));

        Path copiedBest = Files.createDirectory(directory.resolve("copies")).resolve("copied-best.synmodel");
        var inspected = ArtifactInspection.open(bestFile);
        inspected.document().saveAs(inspected.options(), 'w', copiedBest);
        Workflow fromCopiedBest = complete(CliOptions.parse("resume", "--run", copiedBest.toString()));
        assertEquals(0, fromCopiedBest.exitCode(), fromCopiedBest.status());
        assertEquals(RunPhase.EARLY_STOPPED, fromCopiedBest.snapshot().phase());
        assertEquals(latest.metrics().monitor(), fromCopiedBest.snapshot().metrics().monitor());
        assertArrayEquals(bestBytes, Files.readAllBytes(bestFile));

        for (String output : List.of("--checkpoint", "--save-model", "--save-inference")) {
            Workflow collision = complete(CliOptions.parse("resume", "--run", latestFile.toString(), "--data", trainData.toString(),
                    "--validation-data", validationData.toString(), output, aliasedBest.toString()));
            assertEquals(2, collision.exitCode());
            assertTrue(collision.trace().stream().allMatch(stat -> stat.count() == 0));
            assertArrayEquals(bestBytes, Files.readAllBytes(bestFile));
        }
        Workflow dataCollision = complete(CliOptions.parse("resume", "--run", latestFile.toString(), "--data", aliasedBest.toString(),
                "--validation-data", validationData.toString()));
        assertEquals(2, dataCollision.exitCode());
        assertTrue(dataCollision.status().contains("Best checkpoint"));
        assertTrue(dataCollision.trace().stream().allMatch(stat -> stat.count() == 0));
        Workflow badMetric = complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", trainData.toString(),
                "--validation-data", validationData.toString(), "--epochs", "2", "--monitor", "val_loss"));
        assertEquals(2, badMetric.exitCode());
        assertTrue(badMetric.trace().stream().allMatch(stat -> stat.count() == 0));

        var output = new ByteArrayOutputStream();
        var error = new ByteArrayOutputStream();
        int code = SynaptikStudio.launch(new String[] {"resume", "--run", latestFile.toString(), "--data", trainData.toString(),
                        "--validation-data", validationData.toString(), "--headless"},
                new PrintStream(output, true, StandardCharsets.UTF_8), new PrintStream(error, true, StandardCharsets.UTF_8));
        assertEquals(0, code, error.toString(StandardCharsets.UTF_8));
        String report = output.toString(StandardCharsets.UTF_8);
        assertTrue(report.contains("EARLY_STOPPED"));
        assertTrue(report.contains("bad epochs 2/2"));
        assertTrue(report.contains("Early stop:"));
        assertTrue(report.contains("keeping current weights"));
    }

    @Test void scheduledPlateauWorkerPersistsExactResumeAndDisplaysIndependentPatience() throws Exception {
        Path modelFile = directory.resolve("scheduled-model.synmodel");
        Path legacyModel = directory.resolve("unscheduled-model.synmodel");
        Path data = directory.resolve("scheduled-train");
        Path validation = directory.resolve("scheduled-validation");
        Path initialRun = directory.resolve("scheduled-initial.synmodel");
        Path latestRun = directory.resolve("scheduled-last.synmodel");
        Path resumedRun = directory.resolve("scheduled-resumed.synmodel");
        Path bestRun = directory.resolve("scheduled-best.synmodel");
        var model = Model.builder().input(DataType.FLOAT64, 1, 1)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        var schedule = LearningRateSchedule.warmupCosine(2, 6).minRatio(.1);
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults())) {
            var builder = Execution.on(runtime).training(model)
                    .initialState(model.initialState(Map.of(model.parameters().getFirst(), HostValue.doubles(Shape.of(1, 1), 2).toByteArray())))
                    .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                    .metric("loss", (value, target) -> MetricValue.mean(value.sub(target).mul(value.sub(target))))
                    .optimizer(new Sgd(.2));
            try (var session = builder.compile()) { session.save(legacyModel); }
            try (var session = builder.learningRate(schedule).gradientAccumulation()
                    .parameterGroup(new io.github.pho001.synaptik.training.optimizer.ParameterGroup(model.parameters(), new Sgd(.1, .4, .01)))
                    .compile()) { session.save(modelFile); }
        }
        var one = HostValue.doubles(Shape.of(1, 1), 1);
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(one, HostValue.doubles(Shape.of(1, 1), 0)), 1)));
        BatchFiles.save(validation, List.of(new TrainingBatch(List.of(one, HostValue.doubles(Shape.of(1, 1), 10)), 1)));
        Workflow training = new Workflow(CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(),
                "--validation-data", validation.toString(), "--epochs", "8", "--start-paused",
                "--plateau", "loss", "--plateau-patience", "1", "--monitor", "loss", "--patience", "3",
                "--best-checkpoint", bestRun.toString(), "--checkpoint", latestRun.toString(), "--accumulation-steps", "3"));
        training.start();
        try {
            await(() -> training.snapshot() != null && training.snapshot().phase() == RunPhase.PAUSED);
            assertEquals(0, training.snapshot().metrics().learningRate().orElseThrow().updates());
            training.save('w').get(60, TimeUnit.SECONDS);
            Files.copy(latestRun, initialRun);
            training.resume();
            await(training::done);
            assertEquals(0, training.exitCode(), training.status());
        } finally { training.stop(); training.awaitCleanup(); }
        var expected = RunFiles.load(latestRun);
        assertEquals(RunPhase.EARLY_STOPPED, training.snapshot().phase());
        assertEquals(4, expected.metrics().learningRate().orElseThrow().updates());
        assertEquals(.025, expected.metrics().learningRate().orElseThrow().baseRate());
        assertEquals(3, expected.metrics().plateau().orElseThrow().reductions());
        assertEquals(0, expected.metrics().plateau().orElseThrow().history().badEpochs());
        assertEquals(3, expected.metrics().monitor().orElseThrow().badEpochs());
        assertEquals(schedule, expected.model().program().training().orElseThrow().learningRate().orElseThrow());
        Workflow resumed = complete(CliOptions.parse("resume", "--run", initialRun.toString(), "--data", data.toString(),
                "--validation-data", validation.toString(), "--checkpoint", resumedRun.toString()));
        assertEquals(0, resumed.exitCode(), resumed.status());
        var actual = RunFiles.load(resumedRun);
        assertEquals(expected.options(), actual.options());
        assertEquals(expected.metrics().learningRate(), actual.metrics().learningRate());
        assertEquals(expected.metrics().plateau(), actual.metrics().plateau());
        assertEquals(expected.metrics().monitor(), actual.metrics().monitor());
        for (var entry : expected.model().state().schema().entries()) {
            assertEquals(-1, expected.model().state().data(entry.name()).mismatch(actual.model().state().data(entry.name())));
        }
        Workflow unsupported = complete(CliOptions.parse("train", "--model", legacyModel.toString(), "--data", data.toString(),
                "--validation-data", validation.toString(), "--epochs", "2", "--plateau", "loss"));
        assertEquals(2, unsupported.exitCode());
        assertTrue(unsupported.status().contains("runtime learning rate support"));
        assertTrue(unsupported.trace().stream().allMatch(stat -> stat.count() == 0));
        Workflow unknownMetric = complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(),
                "--validation-data", validation.toString(), "--epochs", "2", "--plateau", "val_loss"));
        assertEquals(2, unknownMetric.exitCode());
        assertTrue(unknownMetric.trace().stream().allMatch(stat -> stat.count() == 0));
        Workflow collision = complete(CliOptions.parse("resume", "--run", latestRun.toString(), "--data", data.toString(),
                "--validation-data", validation.toString(), "--checkpoint", bestRun.toString()));
        assertEquals(2, collision.exitCode());
        assertTrue(collision.trace().stream().allMatch(stat -> stat.count() == 0));
        var output = new ByteArrayOutputStream();
        var error = new ByteArrayOutputStream();
        int code = SynaptikStudio.launch(new String[]{"resume", "--run", latestRun.toString(), "--data", data.toString(),
                        "--validation-data", validation.toString(), "--headless"},
                new PrintStream(output, true, StandardCharsets.UTF_8), new PrintStream(error, true, StandardCharsets.UTF_8));
        assertEquals(0, code, error.toString(StandardCharsets.UTF_8));
        String report = output.toString(StandardCharsets.UTF_8);
        assertTrue(report.contains("Compiled learning rate schedule: WarmupCosine"));
        assertTrue(report.contains("Next learning rate"));
        assertTrue(report.contains("accepted optimizer updates 4"));
        assertTrue(report.contains("bad epochs 0/1 | reductions 3"));
        assertTrue(report.contains("bad epochs 3/3"));
    }

    @Test void pendingGroupedWorkerResumeMatchesUninterruptedNativeSumAndSavedWindow() throws Exception {
        Path modelFile = directory.resolve("grouped-model.synmodel");
        Path data = directory.resolve("grouped-data");
        Path pendingRun = directory.resolve("pending-run.synmodel");
        Path resumedRun = directory.resolve("resumed-grouped-run.synmodel");
        Path pausedRun = directory.resolve("paused-grouped-run.synmodel");
        var model = Model.builder().input(DataType.FLOAT64, 1, 1)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1)))
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        var initial = model.initialState(Map.of(
                model.parameters().get(0), HostValue.doubles(Shape.of(1, 1), 2).toByteArray(),
                model.parameters().get(1), HostValue.doubles(Shape.of(1, 1), 3).toByteArray()));
        var batch = new TrainingBatch(List.of(HostValue.doubles(Shape.of(1, 1), 1),
                HostValue.doubles(Shape.of(1, 1), 0)), 1);
        BatchFiles.save(data, List.of(batch, batch, batch, batch, batch));
        io.github.pho001.synaptik.state.StateSnapshot expected;
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults());
             var session = Execution.on(runtime).training(model).initialState(initial)
                     .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                     .optimizer(new Sgd(.001, .5, .01).nesterov(true))
                     .parameterGroup(new io.github.pho001.synaptik.training.optimizer.ParameterGroup(
                             List.of(model.parameters().get(1)),
                             new io.github.pho001.synaptik.training.optimizer.Adam(.002, .8, .95, 1e-7, .02)))
                     .learningRate(LearningRateSchedule.warmupCosine(2, 12).minRatio(.2))
                     .gradientAccumulation().compile();
             var source = BatchFiles.open(data)) {
            // A previously used session may have accepted more updates than the attached run's microbatches.
            session.run(batch.inputs());
            session.run(batch.inputs());
            session.save(modelFile);
            session.run(batch.inputs(), io.github.pho001.synaptik.training.GradientMode.ACCUMULATE);
            source.peek();
            source.advance();
            var checkpoint = new RunCheckpoint(session.artifact(), new RunOptions(1).accumulationSteps(3),
                    source.snapshot(), new RunProgress(1, 1, 0, java.util.OptionalDouble.empty(), 0, 0));
            RunFiles.save(pendingRun, checkpoint);
            assertEquals(2, checkpoint.metrics().accumulation().orElseThrow().optimizerUpdates());
            assertEquals(1, checkpoint.metrics().accumulation().orElseThrow().pendingBatches());
            session.run(batch.inputs(), io.github.pho001.synaptik.training.GradientMode.ACCUMULATE);
            session.run(batch.inputs(), io.github.pho001.synaptik.training.GradientMode.ACCUMULATE_AND_STEP);
            session.run(batch.inputs(), io.github.pho001.synaptik.training.GradientMode.ACCUMULATE);
            session.run(batch.inputs(), io.github.pho001.synaptik.training.GradientMode.ACCUMULATE_AND_STEP);
            expected = session.artifact().state();
        }
        var paused = new Workflow(CliOptions.parse("resume", "--run", pendingRun.toString(), "--data", data.toString(),
                "--start-paused", "--checkpoint", pausedRun.toString()));
        paused.start();
        try {
            await(() -> paused.snapshot() != null && paused.snapshot().phase() == RunPhase.PAUSED);
            assertEquals(3, paused.snapshot().options().accumulationSteps());
            assertEquals(1, paused.snapshot().metrics().accumulation().orElseThrow().pendingBatches());
            paused.save('w').get(60, TimeUnit.SECONDS);
            var saved = RunFiles.load(pausedRun);
            assertEquals(1, saved.metrics().accumulation().orElseThrow().pendingBatches());
            assertEquals(2, saved.metrics().learningRate().orElseThrow().updates());
            paused.stop();
            await(paused::done);
            assertEquals(0, paused.exitCode(), paused.status());
        } finally { paused.stop(); paused.awaitCleanup(); }
        var resumed = complete(CliOptions.parse("resume", "--run", pausedRun.toString(), "--data", data.toString(),
                "--checkpoint", resumedRun.toString()));
        assertEquals(0, resumed.exitCode(), resumed.status());
        var actual = RunFiles.load(resumedRun);
        assertEquals(5, actual.progress().completedBatches());
        assertEquals(4, actual.metrics().accumulation().orElseThrow().optimizerUpdates());
        assertEquals(0, actual.metrics().accumulation().orElseThrow().pendingBatches());
        assertEquals(actual.metrics().learningRate().orElseThrow().updates(),
                actual.metrics().accumulation().orElseThrow().optimizerUpdates());
        for (var entry : expected.schema().entries()) {
            assertEquals(-1, expected.data(entry.name()).mismatch(actual.model().state().data(entry.name())), entry.name());
        }
        var output = new ByteArrayOutputStream();
        var error = new ByteArrayOutputStream();
        assertEquals(0, SynaptikStudio.launch(new String[]{"resume", "--run", pendingRun.toString(), "--data", data.toString(), "--headless"},
                new PrintStream(output, true, StandardCharsets.UTF_8), new PrintStream(error, true, StandardCharsets.UTF_8)),
                error.toString(StandardCharsets.UTF_8));
        assertTrue(output.toString(StandardCharsets.UTF_8).contains("Pending gradient batches 0 | accepted optimizer updates 4"));
    }

    @Test void accumulationCapabilityFailsBeforeNativeCompilationWithoutRewritingArtifact() throws Exception {
        Path model = directory.resolve("non-accumulating.synmodel");
        var type = new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 1));
        var definition = Model.builder().input(type).named("head").linear(1).build();
        var objective = new ModelPreparation.Objective(0, type,
                (output, target) -> output.sub(target).mul(output.sub(target)).sum(), Map.of());
        Artifacts.save(model, ModelPreparation.training(definition, definition.initialState(),
                objective, Optional.empty(), new Sgd(.01), false, Optional.empty()));
        Path data = directory.resolve("valid-data");
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(
                HostValue.doubles(Shape.of(2, 1), 1, 3), HostValue.doubles(Shape.of(2, 1), 1, 0)), 2)));
        byte[] original = Files.readAllBytes(model);
        var workflow = complete(CliOptions.parse("train", "--model", model.toString(), "--data", data.toString(),
                "--epochs", "1", "--accumulation-steps", "2"));
        assertEquals(2, workflow.exitCode());
        assertTrue(workflow.trace().stream().filter(phase -> phase.phase() == TracePhase.COMPILE)
                .allMatch(phase -> phase.count() == 0));
        assertArrayEquals(original, Files.readAllBytes(model));
    }

    @Test void ireeWorkerExportsAndResumesStoredRuntimeWithExactOptimizerAndProgress() throws Exception {
        Path modelFile = directory.resolve("iree-source.synmodel");
        Path data = directory.resolve("iree-training.batches");
        Path checkpoint = directory.resolve("iree-first-run.synmodel");
        Path savedModel = directory.resolve("iree-first.synmodel");
        Path inference = directory.resolve("iree-first-inference.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 1, 1)
                .linear(Tensor.input(DataType.FLOAT32, Shape.of(1, 1))).build();
        String parameter = model.parameters().getFirst();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"));
             var session = Execution.on(runtime).training(model)
                     .initialState(model.initialState(Map.of(parameter, HostValue.floats(Shape.of(1, 1), 2).toByteArray())))
                     .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                     .optimizer(new Sgd(.01, .5, 0)).learningRate(LearningRateSchedule.constant()).compile()) {
            session.save(modelFile);
        }
        var input = HostValue.floats(Shape.of(1, 1), 3);
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(input, HostValue.floats(Shape.of(1, 1), 0)), 1)));
        byte[] originalModel = Files.readAllBytes(modelFile), originalData = Files.readAllBytes(data);

        // complete() joins the worker, so every subsequent open outlives the original native owner.
        Workflow first = complete(CliOptions.parse("train", "--runtime", "iree", "--backend", "cpu", "--model", modelFile.toString(),
                "--data", data.toString(), "--epochs", "1", "--checkpoint", checkpoint.toString(),
                "--save-model", savedModel.toString(), "--save-inference", inference.toString()));
        assertEquals(0, first.exitCode(), first.status());
        assertEquals(RunPhase.COMPLETED, first.snapshot().phase());
        assertEquals(List.of(RunExport.Status.SAVED, RunExport.Status.SAVED, RunExport.Status.SAVED),
                first.automaticExports().stream().map(RunExport::status).toList());
        var initialRun = RunFiles.load(checkpoint);
        assertEquals("iree", initialRun.configuration().get("runtime.provider"));
        assertEquals("cpu", initialRun.configuration().get("runtime.backend"));
        assertEquals(1, initialRun.progress().completedBatches());
        assertEquals(1, initialRun.progress().completedExamples());
        assertEquals(36, initialRun.progress().lastLoss().orElseThrow(), 1e-5);
        assertEquals(1, initialRun.metrics().learningRate().orElseThrow().updates());
        var exportedModel = Artifacts.load(savedModel);
        assertTrue(exportedModel.program().training().isPresent());
        assertEquals(initialRun.model().state().schema(), exportedModel.state().schema());
        for (var entry : exportedModel.state().schema().entries())
            assertEquals(-1, initialRun.model().state().data(entry.name()).mismatch(exportedModel.state().data(entry.name())));
        assertEquals(1.64, HostValue.copyOf(exportedModel.state().schema().entry(parameter).descriptor(),
                exportedModel.state().data(parameter)).toFloatArray()[0], 1e-5);
        assertTrue(Artifacts.load(inference).program().training().isEmpty());
        assertTrue(RunFiles.decode(exportedModel).isEmpty());
        assertTrue(assertThrows(java.io.IOException.class, () -> RunPreparation.open(CliOptions.parse(
                "resume", "--run", savedModel.toString()))).getMessage().contains("no saved training run"));
        for (var freshSource : List.of(savedModel, checkpoint)) {
            var fresh = CliOptions.parse("train", "--model", freshSource.toString(), "--data", data.toString(), "--epochs", "1");
            try (var prepared = RunPreparation.open(fresh)) {
                assertNull(prepared.saved());
                assertEquals(0, prepared.source().snapshot().position());
                assertEquals(-1, exportedModel.state().data(parameter).mismatch(prepared.model().state().data(parameter)));
                assertEquals(0, io.github.pho001.synaptik.training.schedule.LearningRateState.from(prepared.model().state(),
                        prepared.model().program().training().orElseThrow().optimizer()).updates());
            }
        }
        byte[] originalCheckpoint = Files.readAllBytes(checkpoint);
        Path relativeRun = directory.resolve("relative.synmodel");
        var recipe = new java.util.TreeMap<>(initialRun.configuration());
        recipe.put("training.data", "@/" + data.getFileName());
        RunFiles.save(relativeRun, initialRun.withConfiguration(recipe));
        Path copyDirectory = Files.createDirectory(directory.resolve("copies"));
        Path copy = copyDirectory.resolve("checkpoint.synmodel");
        SavedCheckpoint.copy(CliOptions.parse("resume", "--run", relativeRun.toString()), relativeRun, copy);

        Path resumedRun = directory.resolve("iree-resumed-run.synmodel");
        Path resumedModel = directory.resolve("iree-resumed.synmodel");
        Path resumedInference = directory.resolve("iree-resumed-inference.synmodel");
        // No data or runtime override: both must be recovered from the persisted Studio recipe.
        Workflow resumed = complete(CliOptions.parse("resume", "--run", copy.toString(), "--epochs", "2",
                "--checkpoint", resumedRun.toString(), "--save-model", resumedModel.toString(),
                "--save-inference", resumedInference.toString()));
        assertEquals(0, resumed.exitCode(), resumed.status());
        assertEquals(RunPhase.COMPLETED, resumed.snapshot().phase());
        var actual = RunFiles.load(resumedRun);
        assertEquals("iree", actual.configuration().get("runtime.provider"));
        assertEquals(2, actual.progress().completedBatches());
        assertEquals(2, actual.progress().completedExamples());
        assertEquals(24.2064, actual.progress().lastLoss().orElseThrow(), 1e-4);
        assertEquals(2, actual.metrics().learningRate().orElseThrow().updates());
        // With momentum restored, the second update is 0.4752, not plain SGD's 0.2952.
        assertEquals(1.1648, HostValue.copyOf(actual.model().state().schema().entry(parameter).descriptor(),
                actual.model().state().data(parameter)).toFloatArray()[0], 1e-5);

        Path uninterruptedRun = directory.resolve("iree-uninterrupted.synmodel");
        Workflow uninterrupted = complete(CliOptions.parse("train", "--runtime", "iree", "--backend", "cpu", "--model", modelFile.toString(),
                "--data", data.toString(), "--epochs", "2", "--checkpoint", uninterruptedRun.toString()));
        assertEquals(0, uninterrupted.exitCode(), uninterrupted.status());
        var expected = RunFiles.load(uninterruptedRun);
        assertEquals(expected.options(), actual.options());
        assertEquals(expected.source(), actual.source());
        assertEquals(expected.metrics().learningRate(), actual.metrics().learningRate());
        assertEquals(expected.model().state().schema(), actual.model().state().schema());
        var restoredModel = Artifacts.load(resumedModel);
        assertEquals(actual.model().state().schema(), restoredModel.state().schema());
        for (var entry : actual.model().state().schema().entries()) {
            assertEquals(-1, expected.model().state().data(entry.name()).mismatch(actual.model().state().data(entry.name())));
            assertEquals(-1, actual.model().state().data(entry.name()).mismatch(restoredModel.state().data(entry.name())));
        }
        var restoredInference = Artifacts.load(resumedInference);
        assertTrue(restoredInference.program().training().isEmpty());
        assertEquals(model.schema(), restoredInference.state().schema());
        assertEquals(-1, actual.model().state().data(parameter).mismatch(restoredInference.state().data(parameter)));

        Path inputs = directory.resolve("iree-inputs.batches"), outputs = directory.resolve("iree-predictions.batches");
        BatchFiles.save(inputs, List.of(new TrainingBatch(List.of(input), 1)));
        Workflow prediction = complete(CliOptions.parse("predict", "--runtime", "iree", "--backend", "cpu", "--model", resumedInference.toString(),
                "--data", inputs.toString(), "--output", outputs.toString()));
        assertEquals(0, prediction.exitCode(), prediction.status());
        assertEquals(new PredictionProgress(1, 1, 1, 1, true), prediction.prediction());
        try (var values = BatchFiles.open(outputs)) {
            assertEquals(1, values.batchesPerEpoch());
            assertEquals(3.4944, values.peek().inputs().getFirst().toFloatArray()[0], 1e-5);
        }
        assertArrayEquals(originalModel, Files.readAllBytes(modelFile));
        assertArrayEquals(originalData, Files.readAllBytes(data));
        assertArrayEquals(originalCheckpoint, Files.readAllBytes(checkpoint));
    }

    private static Workflow complete(CliOptions options) {
        Workflow workflow = new Workflow(options);
        workflow.start();
        try { await(workflow::done); return workflow; }
        finally { workflow.stop(); workflow.awaitCleanup(); }
    }

    private static void await(BooleanSupplier condition) {
        assertTimeoutPreemptively(Duration.ofSeconds(90), () -> {
            while (!condition.getAsBoolean()) Thread.sleep(10);
        });
    }
}
