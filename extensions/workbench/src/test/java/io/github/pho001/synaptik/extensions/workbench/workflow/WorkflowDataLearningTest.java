package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.profiling.RuntimeOptimization;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunValidation;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.execution.run.data.BatchSources;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.workbench.model.ModelEditor;
import io.github.pho001.synaptik.extensions.workbench.model.ModelFile;
import io.github.pho001.synaptik.extensions.workbench.model.ModelFixtures;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.TensorBlocks;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.concurrent.CancellationException;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiFunction;
import java.util.stream.IntStream;
import javax.imageio.ImageIO;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@Isolated("Runtime aliases temporarily change the process compiler catalog")
class WorkflowDataLearningTest {
    @ParameterizedTest
    @CsvSource({"true,true", "false,true", "true,false", "false,false"})
    void savingAnInlineModelRebindsEditableModelsAndImportedCaptures(boolean imported, boolean editable,
                                                                   @TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).relu().build();
        var onnx = temp.resolve("source.onnx");
        if (editable) Onnx.write(onnx, ModelPreparation.inference(model, model.initialState()));
        else try (var stream = getClass().getResourceAsStream("/onnx/batch-shape.onnx")) { Files.copy(stream, onnx); }
        var source = imported ? onnx : temp.resolve("source.synmodel");
        if (!imported) Artifacts.save(source, ModelEditor.readSource(onnx, !editable).artifact());
        var loaded = ModelEditor.readSource(source, !editable);
        var target = temp.resolve("saved.synmodel");
        var path = temp.resolve("model.workflow.json");
        var graph = new Workflow();
        var block = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0, imported && !editable
                ? Map.of(WorkflowModels.ONNX_BATCH_SHAPE, WorkflowModels.REPAIR_ONNX_BATCH) : Map.of())
                .withFile(source.getFileName().toString());
        graph.update(block);

        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(source, loaded, () -> {}, Map.of());
                var workflow = new WorkflowEditor(graph, path, worker, () -> {}, (parent, reference) ->
                        parent.showInline(editor, "Workflow", reference.file(), parent::backFromInline));
                try {
                    workflow.openReferencedDocument(block.id());
                    assertEquals(editable, editor.editable());
                    assertDoesNotThrow(() -> editor.save(target));
                    workflow.useSavedModel(editor, target);
                    assertEquals(editable || imported, workflow.needsSave());
                    assertDoesNotThrow(() -> workflow.save(path));
                } finally { workflow.close(); }
            });
        }
        Files.delete(onnx);
        var saved = Workflow.read(path).block(block.id());
        assertFalse(saved.repairsOnnxBatch());
        var reference = temp.resolve(saved.file());
        assertEquals(imported || editable ? target : source, reference);
        var reopened = WorkflowModels.read(reference).model();
        assertEquals(loaded.artifact().program().inputTypes(), reopened.program().inputTypes());
        assertEquals(Artifacts.programFingerprint(loaded.artifact().program()), Artifacts.programFingerprint(reopened.program()));
    }

    @Test void firstModelChoiceCanRequireRepairBeforeTheBlockHasAFile(@TempDir Path temp) throws Exception {
        var input = temp.resolve("conflict.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/batch-repair-required.onnx")) { Files.copy(stream, input); }
        assertThrows(IOException.class, () -> ModelEditor.readSource(input, false));
        var loaded = ModelEditor.readSource(input, true);
        var graph = new Workflow();
        var block = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var path = temp.resolve("batch.workflow.json");
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var empty = new ModelEditor(() -> {});
                var workflow = new WorkflowEditor(graph, path, worker, () -> {}, (parent, reference) ->
                        parent.showInline(empty, "Workflow", "Model", parent::backFromInline));
                try {
                    workflow.openReferencedDocument(block.id());
                    var repaired = new ModelEditor(input, loaded, () -> {}, Map.of());
                    assertTrue(workflow.replaceInlineModel(empty, repaired, input));
                    assertDoesNotThrow(() -> workflow.save(path));
                } finally { workflow.close(); }
            });
        }
        var saved = Workflow.read(path);
        assertTrue(saved.block(block.id()).repairsOnnxBatch());
        var node = WorkflowRun.evaluate(saved.snapshot(), temp, Map.of()).get(block.id());
        assertNull(node.error(), node::error);
        assertEquals(loaded.artifact().program().inputTypes(), WorkflowModels.model(node.value()).model().program().inputTypes());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void savingWhileChangingBatchModeEvaluatesOnlyTheFinalInlineBinding(boolean overwriteTrainingSource,
                                                                       @TempDir Path temp) throws Exception {
        var input = temp.resolve("batch.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/batch-shape.onnx")) { Files.copy(stream, input); }
        var original = ModelEditor.readSource(input, false);
        var dynamic = ModelEditor.readSource(input, true);
        var graph = new Workflow();
        var block = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile(input.toString());
        graph.update(block);
        var path = temp.resolve("batch.workflow.json");
        var first = temp.resolve("fixed.synmodel");
        var last = temp.resolve("dynamic.synmodel");
        Workflow.Block train;
        if (overwriteTrainingSource) {
            Artifacts.save(last, original.artifact());
            var second = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile(last.toString());
            graph.update(second);
            train = graph.add(WorkflowCatalog.TRAIN, 0, 0);
            graph.connect(second.id(), "model", train.id(), 0);
        } else train = null;
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(input, original, () -> {}, Map.of());
                var workflow = new WorkflowEditor(graph, path, worker, () -> {}, (parent, reference) ->
                        parent.showInline(editor, "Workflow", "Model", parent::backFromInline));
                try {
                    if (train != null) workflow.cached.put(train.id(),
                            new WorkflowRun.Node(new WorkflowValue.Model(original.artifact()), null, List.of(), null));
                    workflow.openReferencedDocument(block.id());
                    assertDoesNotThrow(() -> editor.save(first));
                    workflow.useSavedModel(editor, first);
                    workflow.sourceSaved(first);
                    var repaired = new ModelEditor(input, dynamic, () -> {}, Map.of());
                    assertTrue(workflow.replaceInlineModel(editor, repaired, input));
                    assertTrue(graph.block(block.id()).repairsOnnxBatch());
                    assertDoesNotThrow(() -> repaired.save(last));
                    workflow.useSavedModel(repaired, last);
                    if (train != null) assertTrue(workflow.cached.containsKey(train.id()));
                    workflow.sourceSaved(last);
                    if (train != null) assertFalse(workflow.cached.containsKey(train.id()));
                    assertTrue(workflow.ready());
                    assertEquals(last, workflow.referencePath(graph.block(block.id())));
                    assertFalse(graph.block(block.id()).repairsOnnxBatch());
                    workflow.backFromInline();
                    assertEquals(overwriteTrainingSource, workflow.ready(), "Invalidated training needs an explicit Run");
                } finally { workflow.close(); }
            });
        }
        Files.delete(input);
        assertEquals(dynamic.artifact().program().inputTypes(), WorkflowModels.read(last).model().program().inputTypes());
    }

    @Test void exportedOnnxInvalidatesTheCachedModelBeforeTheNextInferenceEdit(@TempDir Path temp) throws Exception {
        var path = temp.resolve("active.onnx");
        var first = Model.builder().input(DataType.FLOAT32, 1).relu().build();
        var second = Model.builder().input(DataType.FLOAT32, 1).identity().build();
        Onnx.write(path, ModelPreparation.inference(first, first.initialState()));
        var workflow = new Workflow();
        var input = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile(path.toString());
        workflow.update(load);
        var infer = workflow.add(WorkflowCatalog.INFERENCE, 0, 0);
        workflow.connect(load.id(), "model", infer.id(), 0);
        workflow.connect(input.id(), "tensor", infer.id(), 1);
        var cached = WorkflowRun.evaluate(workflow.snapshot(), temp, Map.of(input.id(), tensorNode(HostValue.floats(Shape.of(1), -2))));
        assertArrayEquals(new float[]{0}, WorkflowModels.tensor(cached.get(infer.id()).value()).toFloatArray());
        Files.createDirectory(temp.resolve("other"));
        var destination = ModelEditor.exportTarget(temp.resolve("other/../active"));
        assertEquals(path.toRealPath(), destination);
        ModelEditor.exportOnnx(destination, ModelPreparation.inference(second, second.initialState()), Onnx.ExportOptions.DEFAULT, true);
        var remaining = new java.util.HashMap<String, WorkflowRun.Node>();
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(workflow, temp.resolve("model.workflow.json"), worker, () -> {});
                try {
                    editor.cached.putAll(cached);
                    editor.sourceSaved(destination);
                    remaining.putAll(editor.cached);
                } finally { editor.close(); }
            });
        }
        assertEquals(java.util.Set.of(input.id()), remaining.keySet());
        var settings = new java.util.HashMap<>(infer.parameters());
        settings.put("compiler", "XLA");
        workflow.update(infer.withParameters(settings));
        var result = WorkflowRun.evaluate(workflow.snapshot(), temp, remaining);
        assertArrayEquals(new float[]{-2}, WorkflowModels.tensor(result.get(infer.id()).value()).toFloatArray());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void batchDiagnosticsAndExportAgreeWithTheStandaloneEditor(boolean repair, @TempDir Path temp) throws Exception {
        var path = temp.resolve("batch.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/batch-shape.onnx")) { Files.copy(stream, path); }
        var standalone = ModelEditor.readSource(path, repair);
        var graph = new Workflow();
        var loader = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0, repair
                ? Map.of(WorkflowModels.ONNX_BATCH_SHAPE, WorkflowModels.REPAIR_ONNX_BATCH) : Map.of()).withFile(path.toString());
        graph.update(loader);
        var saver = graph.add(WorkflowCatalog.SAVE_MODEL, 200, 0, Map.of("format", "ONNX inference"));
        graph.connect(loader.id(), "model", saver.id(), 0);
        var results = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        var loaded = results.get(loader.id());
        assertNull(loaded.error(), loaded::error);
        var model = WorkflowModels.model(loaded.value()).model();
        assertEquals(Artifacts.programFingerprint(standalone.artifact().program()), Artifacts.programFingerprint(model.program()));
        assertEquals(standalone.artifact().program().portNames(), model.program().portNames());
        assertEquals(standalone.artifact().program().source().isPresent(), model.program().source().isPresent());
        assertEquals(repair, standalone.file().repaired());
        var report = assertInstanceOf(Figure.ValuesTable.class, loaded.figures().getFirst());
        assertEquals(WorkflowModels.onnxBatchReport(standalone.file()), report);
        assertEquals(repair ? 2 : 1, report.rows().size());
        assertEquals(List.of("middle", "0", "1", "batch"), report.rows().getFirst());
        write(path, results.get(saver.id()));
        var exported = Onnx.read(path);
        assertEquals(model.program().portNames(), exported.program().portNames());
        var values = HostValue.longs(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        try (var runtime = Runtimes.open()) {
            for (var artifact : List.of(standalone.artifact(), model, exported)) {
                try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                    if (repair) {
                        var output = session.run(List.of(values)).getFirst();
                        assertEquals(Shape.of(2, 1, 3), output.descriptor().shape());
                        assertArrayEquals(values.toLongArray(), output.toLongArray());
                    } else assertThrows(IllegalArgumentException.class, () -> session.run(List.of(values)));
                }
            }
        }
    }

    @Test void missingExternalWeightsFailIdenticallyInBothOpenPaths(@TempDir Path temp) throws Exception {
        var path = temp.resolve("missing.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/external-linear.onnx")) { Files.copy(stream, path); }
        var failure = assertThrows(IOException.class, () -> ModelEditor.readSource(path, false));
        var graph = new Workflow();
        var load = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile(path.toString());
        graph.update(load);
        var result = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of()).get(load.id());
        assertTrue(result.error().contains(failure.getMessage()), result::error);
    }

    @Test void csvExportsSignalOnDemandAndEscapesTableCells(@TempDir Path temp) throws Exception {
        var block = new Workflow().add(WorkflowCatalog.CSV_EXPORT, 0, 0);
        var samples = new double[]{1, 2, 3, 4};
        var source = WorkflowRun.stream(new WorkflowSignal.Samples(Set.of(), 2, 2, samples));
        var export = WorkflowData.csvExport(block, null, new WorkflowRun.Inputs(source));
        var file = (Figure.FileOutput) export.figures().getFirst();
        samples[0] = 5;
        var path = temp.resolve("rows.csv");
        assertFalse(Files.exists(path));
        file.writer().write(path);
        assertEquals(List.of("time,Left,Right", "0.0,1.0,2.0", "0.5,3.0,4.0"), Files.readAllLines(path));

        var table = new WorkflowValue.Table(List.of("column"), List.of(List.of("a,\nb\"")));
        var node = new WorkflowRun.Node(table, null, List.of(), null);
        var tableExport = WorkflowData.csvExport(block, null, new WorkflowRun.Inputs(node));
        ((Figure.FileOutput) tableExport.figures().getFirst()).writer().write(path);
        assertEquals("column" + System.lineSeparator() + "\"a,\nb\"\"\"" + System.lineSeparator(), Files.readString(path));
    }

    private static final Path EXAMPLES = Path.of("examples").toAbsolutePath();

    @Test void trainsAndEvaluatesAStoredModelWithMultipleOrderedInputs(@TempDir Path temp) throws Exception {
        var left = HostValue.floats(Shape.of(2, 1), 1, 2);
        var middle = HostValue.floats(Shape.of(2, 1), 3, 5);
        var right = HostValue.floats(Shape.of(2, 2), 7, 11, 13, 17);
        var targets = HostValue.floats(Shape.of(2, 4), 1, 3, 7, 11, 2, 5, 13, 17);
        var data = List.of(left, middle, right, targets);
        var descriptors = data.stream().map(HostValue::descriptor).toList();
        var features = descriptors.subList(0, 3);
        var join = TensorBlocks.primitive("join", features, new IndexOperation.Concat(-1), PrecisionPolicy.FLOAT32);
        var definition = Model.builder().inputExact(features.getFirst())
                .input("middle", features.get(1)).input("right", features.get(2))
                .then("join", join, "middle", "right").named("dense").linear(4).build();
        var model = ModelPreparation.inference(definition, definition.initialState());
        Artifacts.save(temp.resolve("three-inputs.synmodel"), model);
        var batchFile = temp.resolve("data.synbatches");
        BatchFiles.save(batchFile, List.of(new TrainingBatch(data, 2)));
        var graph = new Workflow();
        var file = graph.add(WorkflowCatalog.BATCH_FILE, 0, 0).withFile(batchFile.getFileName().toString());
        graph.update(file);
        var load = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile("three-inputs.synmodel");
        graph.update(load);
        var batch = graph.add(WorkflowCatalog.DATASET_BATCH, 0, 0, Map.of("size", "2"));
        var train = graph.add(WorkflowCatalog.TRAIN, 0, 0, Map.of("epochs", "2"));
        var inference = graph.add(WorkflowCatalog.INFERENCE, 0, 0);
        var evaluate = graph.add(WorkflowCatalog.EVALUATE, 0, 0);
        graph.connect(file.id(), "dataset", batch.id(), 0);
        graph.connect(load.id(), "model", train.id(), 0);
        graph.connect(batch.id(), "dataset", train.id(), 1);
        graph.connect(train.id(), "model", inference.id(), 0);
        graph.connect(batch.id(), "features", inference.id(), 1);
        graph.connect(batch.id(), "features2", inference.id(), 2);
        graph.connect(batch.id(), "features3", inference.id(), 3);
        graph.connect(train.id(), "model", evaluate.id(), 0);
        graph.connect(batch.id(), "dataset", evaluate.id(), 1);

        var results = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), () -> graph.block(id).kind().label + " · " + node.error()));
        assertEquals(2, new WorkflowRun.TrainResult(results.get(train.id()), "epochs").checkpoint().metrics().lossHistory().size());
        assertArrayEquals(right.toFloatArray(), WorkflowModels.tensor(results.get(batch.id()).output("features3")).toFloatArray());
        var sources = new ModelInputSources(graph.snapshot(), results).find(load.id(), model.program().inputNames());
        assertEquals(Map.of(0, new ModelEditor.InputFeatures("Batch File → Dataset · Input 1", Shape.of(2, 1)),
                1, new ModelEditor.InputFeatures("Batch File → Dataset · Input 2", Shape.of(2, 1)),
                2, new ModelEditor.InputFeatures("Batch File → Dataset · Input 3", Shape.of(2, 2))), sources);
        var predictions = WorkflowModels.tensor(results.get(inference.id()).output("prediction"));
        var comparison = assertInstanceOf(Figure.PlotLines.class, results.get(evaluate.id()).figures().getLast());
        assertArrayEquals(new double[]{predictions.toFloatArray()[0], predictions.toFloatArray()[4]}, comparison.y()[1]);

        var wrong = HostValue.floats(Shape.of(2, 3), 7, 11, 19, 13, 17, 23);
        BatchFiles.save(batchFile, List.of(new TrainingBatch(List.of(left, middle, wrong, targets), 2)));
        var mismatch = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of()).get(train.id());
        assertEquals(1, mismatch.failedInput());
        assertTrue(mismatch.error().contains("TRAINING: Input 3 descriptor mismatch"), mismatch::error);
    }

    @Test void alignsTensorDatasetRowsAndRejectsMismatchedCounts() throws Exception {
        var first = HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4);
        var second = HostValue.ints(Shape.of(2, 1), 5, 6);
        var target = HostValue.floats(Shape.of(2), 7, 8);
        var inputs = new WorkflowRun.Inputs(tensorNode(first), tensorNode(target), tensorNode(second), null);
        var result = WorkflowTensorData.tensors(null, null, inputs);
        var dataset = assertInstanceOf(WorkflowValue.DatasetValue.class, result.value());
        var assembled = WorkflowData.batch(dataset, 0, true);
        assertEquals(List.of(first.descriptor(), second.descriptor(), target.descriptor()),
                assembled.stream().map(HostValue::descriptor).toList());
        assertArrayEquals(first.toFloatArray(), assembled.getFirst().toFloatArray());
        assertArrayEquals(second.toIntArray(), assembled.get(1).toIntArray());
        assertArrayEquals(target.toFloatArray(), assembled.getLast().toFloatArray());

        var mismatched = new WorkflowRun.Inputs(tensorNode(first), tensorNode(target), tensorNode(HostValue.ints(Shape.of(1, 1), 5)), null);
        assertThrows(IllegalArgumentException.class, () -> WorkflowTensorData.tensors(null, null, mismatched));
    }

    private static WorkflowRun.Node tensorNode(HostValue value) {
        return new WorkflowRun.Node(new WorkflowValue.TensorValue(value), null, List.of(), null);
    }

    @ParameterizedTest(name = "Character generation and regeneration on {0}")
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void generatesCharactersFromTheConnectedModelAndItsVocabulary(String provider, @TempDir Path temp) throws Exception {
        var fixture = characterWorkflow(temp);
        var configuration = RuntimeConfiguration.cpu(provider);
        var results = WorkflowRun.evaluate(fixture.graph().snapshot(), temp, Map.of(), configuration);
        var output = results.get(fixture.generate().id());
        assertNull(output.error());
        var table = assertInstanceOf(WorkflowValue.Table.class, output.output("words"));
        assertEquals(java.util.Collections.nCopies(3, List.of("č", "End of word")), table.rows());

        Files.writeString(temp.resolve("characters.txt"), "<PAD>\n<BOS>\n<EOS>\n<UNK>\na\nb\n");
        var mismatch = WorkflowRun.evaluate(fixture.graph().snapshot(), temp,
                Map.of(fixture.source().id(), results.get(fixture.source().id())), configuration);
        assertTrue(mismatch.get(fixture.generate().id()).error().contains("vocabulary size"));
        var regenerated = WorkflowText.regenerate(fixture.generate(), output.generation(), message -> {});
        assertTrue(regenerated.generation().seed() != output.generation().seed());
        assertEquals(table, regenerated.value());
    }

    @Test void regenerationReopensTheProviderUsedForTheOriginalWords(@TempDir Path temp) throws Exception {
        var fixture = characterWorkflow(temp);
        var alias = "workbench-generation-xla";
        WorkflowRun.Node output;
        try (var registration = WorkflowRuntimeFixtures.registerXlaAlias(alias)) {
            output = WorkflowRun.evaluate(fixture.graph().snapshot(), temp, Map.of(), RuntimeConfiguration.cpu(alias))
                    .get(fixture.generate().id());
            assertNull(output.error(), output::error);
        }

        var error = assertThrows(IllegalArgumentException.class,
                () -> WorkflowText.regenerate(fixture.generate(), output.generation(), message -> {}));
        assertEquals("Runtime provider is not installed: " + alias, error.getMessage());
    }

    private record CharacterWorkflow(Workflow graph, Workflow.Block source, Workflow.Block generate) {}

    private static CharacterWorkflow characterWorkflow(Path temp) throws Exception {
        var shape = Shape.of(1, 4);
        var model = Model.define(PrecisionPolicy.FLOAT32, List.of(new TensorDescriptor(DataType.INT64, shape),
                new TensorDescriptor(DataType.BOOL, shape)), new StateSchema(List.of()), Map.of(), (inputs, state, mode) -> {
            var tokens = Tensor.iota(Shape.of(1, 4, 5), 2, DataType.INT64);
            return ForwardResult.of(tokens.equalTo(Tensor.scalar(ScalarValue.int64(2))).cast(DataType.FLOAT32)
                    .mul(ScalarValue.float32(100)));
        });
        try (var runtime = Runtimes.open(); var session = Execution.on(runtime).inference(model).compile()) {
            Artifacts.save(temp.resolve("model.synmodel"), session.artifact());
        }
        var vocab = temp.resolve("characters.txt");
        Files.writeString(vocab, "<PAD>\n<BOS>\n<EOS>\n<UNK>\nč\n");
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile("model.synmodel");
        graph.update(source);
        var generate = graph.add(WorkflowCatalog.GENERATE_TEXT, 200, 0, Map.of("samples", "3")).withFile("characters.txt");
        graph.update(generate);
        graph.connect(source.id(), "model", generate.id(), 0);
        return new CharacterWorkflow(graph, source, generate);
    }

    @Test void trainsAndExtendsACharacterTransformerFromTheCorpus(@TempDir Path temp) throws Exception {
        Files.writeString(temp.resolve("words.txt"), "čáp\nkráva\npes\nkočka\nkůň\nvlk\norel\nliška\nvrána\n");
        var graph = new Workflow();
        var corpus = graph.add(WorkflowCatalog.TEXT_CORPUS, 0, 0).withFile("words.txt");
        graph.update(corpus);
        var batches = graph.add(WorkflowCatalog.CHARACTER_DATASET, 0, 0,
                Map.of("batch", "2", "context", "8", "validation", "25"));
        var builder = graph.add(WorkflowCatalog.CHARACTER_TRANSFORMER, 0, 0,
                Map.of("width", "8", "heads", "2", "layers", "1", "feedForward", "16"));
        graph.connect(corpus.id(), "table", batches.id(), 0);
        graph.connect(batches.id(), "train", builder.id(), 0);
        var diagram = graph.add(WorkflowCatalog.MODEL_DIAGRAM, 0, 0);
        graph.connect(builder.id(), "model", diagram.id(), 0);
        var initialized = evaluateWithoutDevice(graph, temp, Map.of());
        for (var block : List.of(builder, diagram)) {
            var result = initialized.get(block.id());
            assertNull(result.error());
            var authored = assertInstanceOf(Figure.AuthoredNetwork.class, result.figures().getFirst()).source();
            var valid = authored.inputs().stream().filter(port -> port.name().equals("valid")).findFirst().orElseThrow();
            var mask = authored.graph().inputs().get(valid.graphInputIndex());
            var decoder = authored.structure().children().stream().filter(use -> use.layer().name().equals("decoder1"))
                    .findFirst().orElseThrow();
            assertEquals(mask, new AuthoredPorts(authored.graph()).inputs(decoder).getLast());
        }
        graph.remove(diagram.id());
        Artifacts.save(temp.resolve("characters.synmodel"), WorkflowModels.model(initialized.get(builder.id()).value()).model());
        graph.remove(builder.id());
        var model = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile("characters.synmodel");
        graph.update(model);
        var train = graph.add(WorkflowCatalog.TRAIN, 0, 0, Map.of("epochs", "2", "rate", "0.0003"));
        var generate = graph.add(WorkflowCatalog.GENERATE_TEXT, 0, 0, Map.of("samples", "3"));
        graph.connect(model.id(), "model", train.id(), 0);
        graph.connect(batches.id(), "train", train.id(), 1);
        graph.connect(batches.id(), "validation", train.id(), 2);
        graph.connect(train.id(), "model", generate.id(), 0);
        graph.connect(batches.id(), "vocabulary", generate.id(), 1);

        var nodes = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        nodes.forEach((id, node) -> assertNull(node.error(), () -> graph.block(id).kind().label + " · " + node.error()));
        var data = assertInstanceOf(WorkflowValue.CharacterBatches.class, nodes.get(batches.id()).output("train"));
        assertEquals(8, data.rows().size());
        assertArrayEquals(new long[8], data.rows().get(7).getLast().toLongArray());
        var first = new WorkflowRun.TrainResult(nodes.get(train.id()), "epochs");
        var history = first.checkpoint().metrics().lossHistory();
        assertEquals(2, history.size());
        assertTrue(history.stream().allMatch(epoch -> epoch.training().isPresent() && epoch.validation().isPresent()));
        assertEquals(3, ((WorkflowValue.Table) nodes.get(generate.id()).value()).rows().size());

        RunFiles.save(temp.resolve("characters-run.synmodel"), first.checkpoint());
        graph.update(model.withFile("characters-run.synmodel"));
        graph.update(train.withParameters(Map.of("epoch", "3")));
        var resumed = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        resumed.forEach((id, node) -> assertNull(node.error(), () -> graph.block(id).kind().label + " · " + node.error()));
        var resumedRun = new WorkflowRun.TrainResult(resumed.get(train.id()), "epoch").checkpoint();
        assertEquals(3, resumedRun.metrics().lossHistory().size());
        assertEquals(history, resumedRun.metrics().lossHistory().subList(0, 2));

        var dataset = nodes.get(batches.id());
        var validation = (WorkflowValue.CharacterBatches) dataset.output("validation");
        var reordered = new ArrayList<>(data.vocabulary().tokens());
        java.util.Collections.swap(reordered, WorkflowText.RESERVED.size(), WorkflowText.RESERVED.size() + 1);
        var vocabulary = new WorkflowValue.Vocabulary(reordered);
        var wrongTrain = new WorkflowValue.CharacterBatches(data.rows(), data.batchSize(), data.context(), vocabulary);
        var wrongValidation = new WorkflowValue.CharacterBatches(validation.rows(), validation.batchSize(), validation.context(), vocabulary);
        var wrong = new WorkflowRun.Node(wrongTrain, null, List.of(), null,
                Map.of("train", wrongTrain, "validation", wrongValidation, "vocabulary", vocabulary));
        var rejected = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of(batches.id(), wrong));
        assertTrue(rejected.get(train.id()).error().contains("same order"));

        graph.update(model);
        graph.update(train.withParameters(Map.of("epochs", "3", "rate", "0.0003")));
        var continued = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of(), message -> {}, Map.of(train.id(), first));
        continued.forEach((id, node) -> assertNull(node.error(), () -> graph.block(id).kind().label + " · " + node.error()));
        var next = new WorkflowRun.TrainResult(continued.get(train.id()), "epochs").checkpoint().metrics().lossHistory();
        assertEquals(3, next.size());
        assertEquals(history, next.subList(0, 2));
    }

    @Test void learnsFromCsvAndExportsRunnableArtifacts(@TempDir Path temp) throws Exception {
        var result = example("tabular-regression");
        var curve = (Figure.PlotLines) result.get("train").figures().getFirst();
        assertEquals(32, curve.x().length);
        assertEquals(List.of("Train", "Validation"), curve.names());
        assertTrue(curve.y()[1][31] < .005, () -> "validation loss " + curve.y()[1][31]);
        var trainingTiming = report(result.get("train"), "Training timing");
        assertEquals(trainingTiming, report(result.get("infer"), "Training timing"));
        var inferenceTiming = report(result.get("infer"), "Inference timing");
        assertTrue(milliseconds(inferenceTiming, "Setup + prediction (ms)") >= milliseconds(inferenceTiming, "Prediction call (ms)"));
        var predictions = WorkflowModels.tensor(result.get("infer").output("prediction"));
        var actual = WorkflowModels.tensor(result.get("testBatch").output("targets"));
        assertArrayEquals(actual.toFloatArray(), predictions.toFloatArray(), .05f);
        var comparison = assertInstanceOf(Figure.PlotLines.class, result.get("test").figures().getLast());
        var testSet = (WorkflowValue.DatasetValue) result.get("testBatch").output("dataset");
        assertEquals(16, comparison.x().length);
        assertEquals(List.of("Actual", "Predicted"), comparison.names());
        for (int i = 0; i < testSet.dataset().size(); i++) {
            assertEquals(i + 1, comparison.x()[i]);
            assertEquals(testSet.dataset().get(i).target().toFloatArray()[0], comparison.y()[0][i]);
        }
        var firstPredictions = predictions.toFloatArray();
        for (int i = 0; i < firstPredictions.length; i++) assertEquals(firstPredictions[i], comparison.y()[1][i]);
        var displayed = assertInstanceOf(Figure.ValuesTable.class, result.get("prediction").figures().getFirst());
        assertEquals(List.of("Sample", "feature_a", "feature_b", "Prediction"), displayed.columns());
        assertEquals(firstPredictions.length, displayed.rows().size());
        var firstFeatures = testSet.dataset().get(0).features().toFloatArray();
        var firstRow = displayed.rows().getFirst();
        assertEquals("1", firstRow.getFirst());
        assertEquals(firstFeatures[0], Double.parseDouble(firstRow.get(1)));
        assertEquals(firstFeatures[1], Double.parseDouble(firstRow.get(2)));
        assertEquals(firstPredictions[0], Double.parseDouble(firstRow.get(3)), 1e-6);

        var nativeModel = temp.resolve("trained.synmodel");
        var onnx = temp.resolve("trained.onnx");
        var checkpoint = temp.resolve("train.synmodel");
        write(nativeModel, result.get("save"));
        write(onnx, result.get("onnx"));
        write(checkpoint, result.get("train"));
        var savedRun = RunFiles.load(checkpoint);
        assertEquals(32, savedRun.metrics().lossHistory().size());
        assertEquals(trainingTiming, WorkflowLearning.trainingTiming(savedRun.model()));
        var savedModel = Artifacts.load(nativeModel);
        assertEquals(savedRun.model().program().source().orElseThrow(), savedModel.program().source().orElseThrow());
        assertEquals(savedRun.model().state().schema(), savedModel.state().schema());
        for (var entry : savedModel.state().schema().entries())
            assertEquals(-1L, savedRun.model().state().data(entry.name()).mismatch(savedModel.state().data(entry.name())),
                    entry.name());
        assertEquals(List.of("features"), savedModel.program().inputNames());
        assertEquals(trainingTiming, WorkflowLearning.trainingTiming(savedModel));
        assertEquals(List.of("features"), Onnx.read(onnx).program().inputNames());

        for (var path : List.of(nativeModel, onnx)) {
            var graph = new Workflow();
            var load = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
            graph.update(load.withFile(path.getFileName().toString()));
            var input = graph.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
            var infer = graph.add(WorkflowCatalog.INFERENCE, 0, 0);
            graph.connect(load.id(), "model", infer.id(), 0);
            graph.connect(input.id(), "tensor", infer.id(), 1);
            var outputs = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of(input.id(), result.get("testBatch").atOutput("features")));
            outputs.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));
            assertArrayEquals(predictions.toFloatArray(), WorkflowModels.tensor(outputs.get(infer.id()).value()).toFloatArray(), 1e-5f);
            var figure = outputs.get(load.id()).figures().getFirst();
            var structure = path.equals(nativeModel) ? assertInstanceOf(Figure.AuthoredNetwork.class, figure).source().structure()
                    : assertInstanceOf(Figure.Network.class, figure).structure();
            assertTrue(ModelFixtures.hasDiagramNodes(structure));
        }
    }

    @Test void trainDetectsFreshAndFrozenSynmodelProgramsAndShowsTheSavedSettings(@TempDir Path temp) throws Exception {
        var demo = example("tabular-regression");
        var graph = new Workflow();
        var loader = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var datasets = graph.add(WorkflowCatalog.DATASET_BATCH, 0, 0);
        var train = graph.add(WorkflowCatalog.TRAIN, 0, 0, Map.of(
                "epochs", "1", "optimizer", "AdamW", "beta1", ".8", "weightDecay", ".02", "loss", "MAE"));
        graph.connect(loader.id(), "model", train.id(), 0);
        graph.connect(datasets.id(), "dataset", train.id(), 1);
        var cache = Map.of(datasets.id(), demo.get("trainBatch"));

        var freshPath = temp.resolve("untrained.synmodel");
        var builder = WorkflowModels.model(demo.get("builder").value()).model();
        var originalProgram = builder.program().withPortNames(List.of("trainingFeatures"), List.of("trainingScores"));
        var originalSource = originalProgram.source().orElseThrow();
        Artifacts.save(freshPath, new ModelArtifact(originalProgram, builder.state(), builder.storedValues()));
        graph.update(loader.withFile(freshPath.toString()));
        var freshResults = WorkflowRun.evaluate(graph.snapshot(), temp, cache);
        var firstRun = freshResults.get(train.id());
        assertNull(firstRun.error(), () -> freshResults.toString());
        var first = WorkflowModels.model(firstRun.value());
        assertEquals(originalSource, first.model().program().source().orElseThrow());
        assertEquals(originalProgram.portNames(), first.model().program().portNames());
        var optimizer = assertInstanceOf(io.github.pho001.synaptik.training.optimizer.AdamW.class,
                first.model().program().training().orElseThrow().optimizer());
        assertEquals(.8, optimizer.beta1());
        assertEquals(.02, optimizer.weightDecay());
        assertTrue(WorkflowLearning.savedSettings(first).rows().contains(List.of("Objective", "MAE")));

        var frozenPath = temp.resolve("trained.synmodel");
        Artifacts.save(frozenPath, first.model());
        graph.update(loader.withFile(frozenPath.toString()));
        graph.update(train.withParameters(Map.of("epochs", "2", "optimizer", "SGD", "loss", "MSE")));
        var nextResults = WorkflowRun.evaluate(graph.snapshot(), temp, cache);
        var secondRun = nextResults.get(train.id());
        assertNull(secondRun.error(), () -> nextResults.toString());
        var second = WorkflowModels.model(secondRun.value());
        assertEquals(optimizer, second.model().program().training().orElseThrow().optimizer());
        assertTrue(WorkflowLearning.savedSettings(second).rows().contains(List.of("Objective", "MAE")));
        var history = assertInstanceOf(Figure.PlotLines.class, secondRun.figures().getFirst());
        assertArrayEquals(new double[]{1, 2}, history.x());
        assertEquals("MAE", history.yLabel());
        var savedSettings = assertInstanceOf(Figure.ValuesTable.class, nextResults.get(loader.id()).figures().getLast());
        assertTrue(savedSettings.rows().contains(List.of("Optimizer", "AdamW")));
    }

    @Test void legacyTrainingBlocksAndNamedPortsReadAsUnifiedTrain(@TempDir Path temp) throws Exception {
        var graph = new Workflow();
        var loader = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var train = graph.add(WorkflowCatalog.TRAIN, 200, 0,
                Map.of("epoch", "32", WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN));
        graph.connect(loader.id(), "model", train.id(), 0);
        var source = temp.resolve("source.workflow.json");
        Workflow.write(source, graph.snapshot());
        var legacy = Files.readString(source)
                .replace("\"kind\": \"ml.train\"", "\"kind\": \"ml.resumeTraining\"")
                .replace("\"kind\": \"ml.loadModel\"", "\"kind\": \"ml.loadCheckpoint\"")
                .replace("\"outputPort\": \"model\"", "\"outputPort\": \"checkpoint\"")
                .replace("\"inputPort\": \"source\"", "\"inputPort\": \"checkpoint\"");
        var old = temp.resolve("old.workflow.json");
        Files.writeString(old, legacy);
        assertTrue(legacy.contains("ml.resumeTraining"));
        assertEquals(Workflow.read(source).snapshot(), Workflow.read(old).snapshot());
        var migrated = temp.resolve("saved.workflow.json");
        Workflow.write(migrated, Workflow.read(old).snapshot());
        assertFalse(Files.readString(migrated).contains("ml.resumeTraining"));
    }

    @Test void trainingAndInferenceCanUseTheNativeCompilerAutotuner() throws Exception {
        var graph = Workflow.read(EXAMPLES.resolve("tabular-regression.workflow.json"));
        var train = graph.block("train");
        var trainingOptions = new java.util.LinkedHashMap<>(train.parameters());
        trainingOptions.putAll(Map.of("epochs", "1", "compiler", "XLA", "device", "CPU", "autotune", "On", "tuningBudget", "5"));
        graph.update(train.withParameters(trainingOptions));
        var infer = graph.block("infer");
        var inferenceOptions = new java.util.LinkedHashMap<>(infer.parameters());
        inferenceOptions.putAll(Map.of("compiler", "XLA", "device", "CPU", "autotune", "On", "tuningBudget", "5"));
        graph.update(infer.withParameters(inferenceOptions));
        var messages = new java.util.ArrayList<String>();
        var nodes = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of(), messages::add, Map.of());
        nodes.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));

        var training = new WorkflowRun.TrainResult(nodes.get("train"), "epochs").checkpoint();
        var profile = RuntimeOptimization.savedProfile(training.configuration()).orElseThrow();
        assertEquals("xla", profile.selected().provider());
        assertEquals(RuntimeOptimization.Autotuning.ON, profile.settings().autotuning());
        assertEquals(8, training.progress().completedBatches());
        assertTrue(messages.stream().anyMatch(message -> message.startsWith("Autotuning ")));
        var compiler = report(nodes.get("infer"), "Compiler settings · effective");
        assertTrue(compiler.rows().contains(List.of("Compiler", "xla")));
        assertTrue(compiler.rows().stream().anyMatch(row -> row.getFirst().equals("Profile")));
        for (String id : List.of("train", "infer")) {
            var benchmarks = report(nodes.get(id), "Compiler benchmarks");
            assertTrue(benchmarks.rows().stream().anyMatch(row -> row.get(0).startsWith("XLA / CPU")
                    && row.get(4).equals("Measured") && Double.parseDouble(row.get(2)) >= 0
                    && Double.parseDouble(row.get(3)) >= Double.parseDouble(row.get(1))));
        }
        for (String id : List.of("train", "infer")) {
            var effective = report(nodes.get(id), "Compiler settings · effective");
            var winner = effective.rows().stream().filter(row -> row.getFirst().equals("Profile")).findFirst().orElseThrow().getLast();
            var timing = report(nodes.get(id), id.equals("train") ? "Latest training run" : "Inference timing");
            assertTrue(timing.rows().contains(List.of("Measured on", "XLA / CPU / " + winner)));
        }

        trainingOptions.put("epochs", "2");
        graph.update(train.withParameters(trainingOptions));
        var extended = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of(), status -> {},
                Map.of("train", new WorkflowRun.TrainResult(nodes.get("train"), "epochs"))).get("train");
        assertNull(extended.error());
        var result = new WorkflowRun.TrainResult(extended, "epochs").checkpoint();
        assertEquals(training.configuration().get("optimization.fingerprint"),
                result.configuration().get("optimization.fingerprint"));
        assertEquals(16, result.progress().completedBatches());
        var summary = report(extended, "Latest training run");
        assertTrue(summary.rows().contains(List.of("Completed epochs", "1 → 2")));
        assertTrue(summary.rows().contains(List.of("New training batches", "8")));
        assertEquals(report(nodes.get("train"), "Training timing").rows().getFirst(),
                report(extended, "Training timing").rows().getFirst());
        assertTrue(report(extended, "Compiler settings · effective").rows().contains(List.of("Selection", "Reused saved profile")));
        assertEquals(report(nodes.get("train"), "Compiler benchmarks"), report(extended, "Compiler benchmarks"));

    }

    @Test void inferenceUsesTheBlockTargetEvenWhenTheWorkflowDefaultCannotOpen() {
        var shape = Shape.of(2);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var schema = new StateSchema(List.of());
        var forward = StateCapture.capture(CaptureRequest.forward(List.of(data.mul(ScalarValue.float32(2)))).withInputs(List.of(data)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(forward, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));

        var workflow = new Workflow();
        var input = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var inherited = workflow.add(WorkflowCatalog.INFERENCE, 0, 0);
        var explicit = workflow.add(WorkflowCatalog.INFERENCE, 0, 0, Map.of("compiler", "XLA", "device", "CPU"));
        for (var inference : List.of(inherited, explicit)) {
            workflow.connect(load.id(), "model", inference.id(), 0);
            workflow.connect(input.id(), "tensor", inference.id(), 1);
        }
        var cached = Map.of(load.id(), new WorkflowRun.Node(new WorkflowValue.Model(model), null, List.of(), null),
                input.id(), tensorNode(HostValue.floats(shape, 2, 3)));
        var configuration = RuntimeConfiguration.metal("xla").option("workers", "2");
        var nodes = WorkflowRun.evaluate(workflow.snapshot(), Path.of("."), cached, configuration);

        var error = nodes.get(inherited.id()).error();
        assertTrue(error != null && error.contains("Unsupported XLA runtime option: workers"), () -> error);
        var result = nodes.get(explicit.id());
        assertNull(result.error(), result::error);
        assertArrayEquals(new float[]{4, 6}, WorkflowModels.tensor(result.output("prediction")).toFloatArray());
        assertTrue(report(result, "Compiler settings · effective").rows().contains(List.of("Compiler", "xla")));
    }

    @Test void freshTrainingBindsAndTrainsOnTheBlockTargetWithoutTheWorkflowDefault() {
        var result = freshTrain("XLA", RuntimeConfiguration.metal("xla").option("workers", "2"));

        assertNull(result.error(), result::error);
        var checkpoint = new WorkflowRun.TrainResult(result, "epochs").checkpoint();
        assertEquals(1, checkpoint.progress().completedBatches());
        assertEquals("features=1", ModelFile.inputBinding(checkpoint.model()));
        var selected = RuntimeOptimization.savedSelection(checkpoint.configuration()).orElseThrow();
        assertEquals("xla", selected.provider());
        assertEquals("cpu", selected.deviceType());
    }

    @Test void freshTrainingWithAutoMeasuresAnotherCompilerWhenTheFirstCannotOpen() {
        assumeTrue(WorkflowRuntimeFixtures.cpuProviders().anyMatch("iree"::equals), "IREE CPU is not installed");
        var configuration = new RuntimeConfiguration("auto", "cpu", 0, Map.of("workers", "1"));
        var result = freshTrain("Auto", configuration);

        assertNull(result.error(), result::error);
        var checkpoint = new WorkflowRun.TrainResult(result, "epochs").checkpoint();
        assertEquals(1, checkpoint.progress().completedBatches());
        var selected = RuntimeOptimization.savedSelection(checkpoint.configuration()).orElseThrow();
        assertEquals("iree", selected.provider());
        assertEquals("cpu", selected.deviceType());
        assertTrue(report(result, "Compiler benchmarks").rows().stream()
                .anyMatch(row -> row.getFirst().startsWith("XLA / CPU") && row.getLast().contains("Unsupported XLA runtime option: workers")));
    }

    @Test void freshTrainingDoesNotFallBackFromAnExplicitCompiler() {
        var result = freshTrain("XLA", RuntimeConfiguration.cpu("xla").option("workers", "1"));
        var error = result.error();
        assertTrue(error != null && error.contains("Unsupported XLA runtime option: workers"), () -> error);
    }

    @Test void freshTrainingPreservesTheOrdinalWhenTheBlockSwitchesCompiler() {
        assumeTrue(WorkflowRuntimeFixtures.cpuProviders().anyMatch("iree"::equals), "IREE CPU is not installed");
        var configuration = RuntimeConfiguration.cpu("xla");
        var admitted = freshTrain("IREE", configuration);
        assertNull(admitted.error(), admitted::error);
        var checkpoint = new WorkflowRun.TrainResult(admitted, "epochs").checkpoint();
        var selected = RuntimeOptimization.savedSelection(checkpoint.configuration()).orElseThrow();
        assertEquals("iree", selected.provider());
        assertEquals(0, selected.deviceOrdinal());

        var unavailable = freshTrain("IREE", configuration.device(1));
        assertEquals("IREE supports only selected device ordinal 0", unavailable.error());
    }

    @Test void freshTrainingCanRunOnAnAdditionalAutotuningProfile() {
        var alias = "workbench-tuning-xla";
        var target = WorkflowRuntimeFixtures.xlaCpuProfile().target();
        var first = new RuntimeDescriptor.Profile("first", Map.of("workers", "1"), target);
        var second = new RuntimeDescriptor.Profile("second", Map.of("optimization-level", "2"), target);
        try (var registration = WorkflowRuntimeFixtures.registerXlaAlias(alias, first, second)) {
            var result = freshTrain(Map.of("autotune", "On"), RuntimeConfiguration.cpu(alias));
            assertNull(result.error(), result::error);
            var checkpoint = new WorkflowRun.TrainResult(result, "epochs").checkpoint();
            assertEquals(1, checkpoint.progress().completedBatches());
            var profile = RuntimeOptimization.savedProfile(checkpoint.configuration()).orElseThrow();
            assertEquals(alias, profile.selected().provider());
            assertEquals("second", profile.name());
            assertTrue(report(result, "Compiler benchmarks").rows().stream()
                    .anyMatch(row -> row.getFirst().endsWith(" / first") && row.getLast().contains("Unsupported XLA runtime option: workers")));
        }
    }

    @Test void invalidTransitionIsRejectedBeforeTrainingStarts() throws Exception {
        var data = datasetNode(HostValue.floats(Shape.of(1), 2), HostValue.floats(Shape.of(1), 5));
        var saved = trainDirect(zeroModel(linearModel(1)), data, null, Map.of("optimizer", "SGD"));
        var configuration = new LinkedHashMap<>(saved.configuration());
        configuration.put("execution.transition.status", "VERIFIED");
        var model = new WorkflowValue.Model(saved.model(), saved.withConfiguration(configuration), null);
        var settings = Map.of("epoch", "2", WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN);
        var error = assertThrows(IllegalArgumentException.class, () -> trainDirect(model, data, null, settings, new WorkflowRun.Observer() {
            @Override public void trainingStarted(Workflow.Block block, WorkflowLearning.LiveLoss loss) {
                fail("Training started with an incomplete transition record");
            }
        }));
        assertTrue(error.getMessage().contains("Inconsistent transition result"), error::getMessage);
    }

    @Test void resumeReportsTheChangedDtypeOnTheCorrespondingDatasetPort() throws Exception {
        var label = HostValue.floats(Shape.of(1), 5);
        var data = datasetNode(HostValue.floats(Shape.of(1), 2), label);
        var wrong = datasetNode(HostValue.doubles(Shape.of(1), 2), label);
        var saved = trainDirect(zeroModel(linearModel(1)), data, data, Map.of("optimizer", "SGD"));
        var model = new WorkflowValue.Model(saved.model(), saved, null);
        var settings = Map.of("epoch", "2", WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN);
        for (int port : List.of(1, 2)) {
            var mismatch = assertThrows(WorkflowRun.InputMismatch.class,
                    () -> trainDirect(model, port == 1 ? wrong : data, port == 2 ? wrong : data, settings));
            assertEquals(port, WorkflowRun.Node.failed(mismatch, null).failedInput());
            assertTrue(mismatch.getMessage().contains("FLOAT64"), mismatch::getMessage);
        }
    }

    @Test void freshTrainingAppliesTheFirstExactSgdUpdateAndResetsMomentumForAFrozenModel(@TempDir Path temp) throws Exception {
        var definition = linearModel(1);
        var sample = datasetNode(HostValue.floats(Shape.of(1), 2), HostValue.floats(Shape.of(1), 5));
        var settings = Map.of("optimizer", "SGD", "rate", ".125", "momentum", ".5");
        var first = trainDirect(zeroModel(definition), sample, null, settings);
        assertEquals(1, first.progress().completedBatches());
        assertEquals(25, first.metrics().lossHistory().getFirst().training().orElseThrow(), 0);
        assertArrayEquals(new float[]{2.5f}, parameter(first, "/weight"));
        assertArrayEquals(new float[]{1.25f}, parameter(first, "/bias"));

        // The same weights can start a fresh run or continue the exact momentum trajectory.
        var model = temp.resolve("weights.synmodel");
        Artifacts.save(model, first.model());
        var second = trainDirect(WorkflowModels.read(model), sample, null, settings);
        assertEquals(1, second.progress().completedBatches());
        assertEquals(1.5625, second.metrics().lossHistory().getFirst().training().orElseThrow(), 0);
        assertArrayEquals(new float[]{1.875f}, parameter(second, "/weight"));
        assertArrayEquals(new float[]{.9375f}, parameter(second, "/bias"));

        var run = temp.resolve("resume.synmodel");
        RunFiles.save(run, first);
        var loadedRun = WorkflowModels.read(run);
        var restarted = trainDirect(loadedRun, sample, null, Map.of(WorkflowLearning.RUN_MODE, WorkflowLearning.NEW_RUN));
        assertEquals(1, restarted.progress().completedBatches());
        assertEquals(second.metrics().lossHistory(), restarted.metrics().lossHistory());
        assertArrayEquals(parameter(second, "/weight"), parameter(restarted, "/weight"));
        var resumed = trainDirect(loadedRun, sample, null,
                Map.of("epoch", "2", WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN));
        assertEquals(2, resumed.progress().completedBatches());
        assertEquals(first.metrics().lossHistory(), resumed.metrics().lossHistory().subList(0, 1));
        assertArrayEquals(new float[]{3.125f}, parameter(resumed, "/weight"));
        assertArrayEquals(new float[]{1.5625f}, parameter(resumed, "/bias"));
        var output = new WorkflowValue.Checkpoint(resumed);
        output.save(run);
        assertEquals(Artifacts.versionToken(run), output.run().publication().opening().orElseThrow().version());
        output.save(run);
        var next = trainDirect(output, sample, null,
                Map.of("epoch", "3", WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN));
        assertEquals(3, next.progress().completedBatches());
        var competing = Artifacts.save(run, RunFiles.encode(first));
        assertThrows(IOException.class, () -> output.save(run));
        assertEquals(competing, Artifacts.versionToken(run));
        var noContinuation = assertThrows(IllegalArgumentException.class, () -> trainDirect(WorkflowModels.read(model),
                sample, null, Map.of(WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN)));
        assertTrue(noContinuation.getMessage().contains("run continuation"));
    }

    @Test void saveModelRejectsAStaleOpenedRunButCanSaveACopy(@TempDir Path temp) throws Exception {
        var sample = datasetNode(HostValue.floats(Shape.of(1), 2), HostValue.floats(Shape.of(1), 5));
        var checkpoint = trainDirect(zeroModel(linearModel(1)), sample, null, Map.of("optimizer", "SGD"));
        var original = temp.resolve("original.synmodel");
        var openedVersion = Artifacts.save(original, RunFiles.encode(checkpoint));

        var graph = new Workflow();
        var loader = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        graph.update(loader.withFile(original.toString()));
        var saver = graph.add(WorkflowCatalog.SAVE_MODEL, 200, 0);
        graph.connect(loader.id(), "model", saver.id(), 0);
        var results = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        var save = results.get(saver.id());
        assertNull(save.error(), save::error);

        // Only the continuation changes, so a model-only comparison would miss this replacement.
        var latest = checkpoint.withConfiguration(Map.of("training.data", "@/newer.synbatches"));
        var latestVersion = Artifacts.replace(original, openedVersion, RunFiles.encode(latest));
        var conflict = assertThrows(IOException.class, () -> write(original, save));
        assertTrue(conflict.getMessage().contains("save as a different file"), conflict::getMessage);
        assertEquals(latestVersion, Artifacts.versionToken(original));

        var copy = temp.resolve("copy.synmodel");
        write(copy, save);
        var copied = RunFiles.load(copy);
        assertEquals(checkpoint.configuration(), copied.configuration());
        assertEquals(checkpoint.progress(), copied.progress());
    }

    @Test void rebasedBestCopiesRetainTheOriginalPublicationVersion(@TempDir Path temp) throws Exception {
        var definition = linearModel(1);
        var target = definition.outputDescriptor();
        var metrics = Map.<String, BiFunction<Tensor, Tensor, MetricValue>>of(
                "loss", (prediction, expected) -> MetricValue.mean(squaredError(prediction, expected)));
        var model = ModelPreparation.training(definition, zeroModel(definition).model().state(),
                new ModelPreparation.Objective(0, target, (prediction, expected) -> squaredError(prediction, expected).mean(), Map.of()),
                Optional.of(new ModelPreparation.Evaluation(0, target, metrics)), new Sgd(.125), false, Optional.empty());
        var directory = temp.toRealPath();
        var batches = directory.resolve("batches.synbatches");
        BatchFiles.save(batches, List.of(new TrainingBatch(List.of(
                HostValue.floats(Shape.of(1, 1), 2), HostValue.floats(Shape.of(1, 1), 5)), 1)));
        var best = directory.resolve("best.synmodel");
        var monitor = ValidationMonitor.minimize("loss").saveBest(best);
        var graph = new Workflow();
        var loader = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        graph.update(loader.withFile(best.toString()));
        var saver = graph.add(WorkflowCatalog.SAVE_MODEL, 200, 0);
        graph.connect(loader.id(), "model", saver.id(), 0);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
             var runner = TrainingRunner.create(Execution.on(runtime), model, train, valid, RunOptions.epochs(1).monitor(monitor))) {
            runner.configuration(Map.of("training.data", "@/batches.synbatches"), best);
            RunFiles.save(best, runner.checkpoint());
            var ordinary = WorkflowRun.evaluate(graph.snapshot(), directory, Map.of()).get(saver.id());
            assertNull(ordinary.error(), ordinary::error);
            var sibling = directory.resolve("unmarked-best-copy.synmodel");
            write(sibling, ordinary);
            var copy = RunFiles.load(sibling);
            assertFalse(copy.publication().publishedBest());
            assertEquals(Artifacts.versionToken(best), copy.publication().bestDestinationVersion().orElseThrow());
            runner.run();
        }
        var originalVersion = Artifacts.versionToken(best);
        var copies = Files.createDirectory(directory.resolve("copies"));
        var save = WorkflowRun.evaluate(graph.snapshot(), directory, Map.of()).get(saver.id());
        assertNull(save.error(), save::error);
        var workflowCopy = copies.resolve("workflow.synmodel");
        write(workflowCopy, save);

        var opened = ModelEditor.readSource(best, false);
        var sameDirectoryCopy = directory.resolve("same-base.synmodel");
        var editorCopy = copies.resolve("editor.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(best, opened, () -> {}, Map.of());
            try {
                assertDoesNotThrow(() -> editor.save(sameDirectoryCopy));
                assertDoesNotThrow(() -> editor.save(editorCopy));
            } finally { editor.close(); }
        });
        assertEquals(originalVersion, Artifacts.versionToken(sameDirectoryCopy));
        for (var copy : List.of(workflowCopy, editorCopy)) {
            var run = WorkflowModels.read(copy).checkpoint();
            assertEquals(Optional.of(originalVersion), run.publication().bestDestinationVersion());
            assertEquals(batches, RunFiles.resolvePath(run.configuration(), "training.data", copy));
        }

        var resumed = WorkflowModels.read(workflowCopy).checkpoint().withOptions(RunOptions.epochs(2).monitor(monitor));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
             var runner = TrainingRunner.resume(Execution.on(runtime), resumed, train, valid)) {
            runner.run();
        }
        assertEquals(1, RunFiles.load(best).metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
    }

    @Test void quantileTrainingUsesOneTargetAndPublishesOneTermPerQuantile() throws Exception {
        var sample = datasetNode(HostValue.floats(Shape.of(1), 0), HostValue.floats(Shape.of(1), 2));
        var result = trainDirect(zeroModel(linearModel(2)), sample, sample,
                Map.of("optimizer", "SGD", "rate", ".125", "loss", "Quantile", "quantiles", ".25, .75"));
        assertArrayEquals(new float[]{.015625f, .046875f}, parameter(result, "/bias"));
        var epoch = result.metrics().lastEpoch().orElseThrow();
        var training = epoch.training().totals().getFirst();
        assertEquals(2, training.count());
        assertEquals(2, training.total(), 0);
        var evaluation = epoch.validation().orElseThrow().totals().getFirst();
        assertEquals(2, evaluation.count());
        assertEquals(1.9609375, evaluation.total(), 0);
    }

    @Test void maskedCharacterMetricsWeightByTokensAcrossUnevenAndEmptyBatches() throws Exception {
        var shape = Shape.of(1, 3);
        var shift = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("shift", StateRole.PARAMETER, shift.descriptor())));
        var ids = new TensorDescriptor(DataType.INT64, shape);
        var mask = new TensorDescriptor(DataType.BOOL, shape);
        var logits = Model.define(PrecisionPolicy.FLOAT32, List.of(ids, mask), schema, Map.of("shift", shift), (inputs, state, mode) -> {
            var tokens = Tensor.iota(Shape.of(1, 3, 5), 2, DataType.INT64);
            return ForwardResult.of(tokens.equalTo(Tensor.scalar(ScalarValue.int64(1))).cast(DataType.FLOAT32)
                    .mul(ScalarValue.float32((float) Math.log(4))).add(state.get("shift")));
        });
        var definition = Model.builder().inputExact(ids).input("valid", mask).then("logits", logits, "valid").build();
        var vocabulary = new WorkflowValue.Vocabulary(List.of("<PAD>", "<BOS>", "<EOS>", "<UNK>", "a"));
        var zero = zeroModel(definition);
        var model = new WorkflowValue.Model(WorkflowText.bindVocabulary(zero.model(), vocabulary.tokens()));
        var train = characterBatches(vocabulary, new long[]{1, 0, 0}, new long[]{2, 2, 2}, new long[]{0, 0, 0});
        var valid = characterBatches(vocabulary, new long[]{2, 0, 0}, new long[]{1, 1, 1});
        var result = trainDirect(model, train, valid, Map.of("optimizer", "SGD"));
        var epoch = result.metrics().lastEpoch().orElseThrow();
        var training = epoch.training().totals().getFirst();
        var evaluation = epoch.validation().orElseThrow().totals().getFirst();
        double logTwo = Math.log(2);
        assertEquals(4, training.count());
        assertEquals(10 * logTwo, training.total(), 1e-5);
        assertEquals(4 * logTwo / 3, epoch.trainingBatchMean().orElseThrow(), 1e-5);
        assertEquals(4, evaluation.count());
        assertEquals(6 * logTwo, evaluation.total(), 1e-5);
    }

    @Test void compilerMeasurementsLeaveBothInputCursorsAndInitialValuesUnchanged(@TempDir Path temp) throws Exception {
        var input = linearModel(1).inputDescriptor();
        var model = zeroModel(Model.builder().input(input).linear(1).relu().build());
        var source = model.model().program().source().orElseThrow();
        var definition = Model.fromSource(source, model.model().state());
        var target = definition.outputDescriptor();
        var metrics = Map.<String, BiFunction<Tensor, Tensor, MetricValue>>of(
                "loss", (p, t) -> MetricValue.mean(squaredError(p, t)));
        var artifact = ModelPreparation.training(definition, model.model().state(),
                new ModelPreparation.Objective(0, target, (p, t) -> squaredError(p, t).mean(), metrics),
                Optional.of(new ModelPreparation.Evaluation(0, target, metrics)), new Sgd(.125), false, Optional.empty());
        var beforeValues = new LinkedHashMap<String, byte[]>();
        for (var entry : artifact.state().schema().entries())
            beforeValues.put(entry.name(), artifact.state().data(entry.name()).toArray(JAVA_BYTE));
        var workflow = new Workflow();
        var block = workflow.add(WorkflowCatalog.TRAIN, 0, 0,
                Map.of("compiler", "XLA", "device", "CPU", "autotune", "On", "tuningBudget", "5"));
        var context = new WorkflowRun.Context(RuntimeConfiguration.cpu("xla"), () -> fail("Must use a private compiler runtime."),
                Path.of("."), workflow.snapshot(), Map.of(), Set.of(), Map.of(), message -> {}, Map.of(), WorkflowRun.Observer.NONE);
        var feature = HostValue.floats(Shape.of(1), 2);
        var label = HostValue.floats(Shape.of(1), 5);
        try (var train = BatchSources.from(Datasets.memory(List.of(List.of(feature, label))))
                .batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build();
             var valid = BatchSources.from(Datasets.memory(List.of(List.of(feature, label))))
                     .batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var beforeTraining = train.snapshot();
            var beforeValidation = valid.snapshot();
            var plan = WorkflowCompiler.training(block, context, artifact, train, valid, 1, Map.of());
            assertTrue(plan.profile().attempts().stream().anyMatch(attempt -> attempt.outcome() == RuntimeOptimization.Outcome.MEASURED));
            var other = Model.builder().input(input).linear(1).tanh().build();
            var changed = ModelPreparation.training(other, model.model().state(),
                    new ModelPreparation.Objective(0, target, (p, t) -> squaredError(p, t).mean(), metrics),
                    Optional.of(new ModelPreparation.Evaluation(0, target, metrics)), new Sgd(.125), false, Optional.empty());
            var defaults = workflow.add(WorkflowCatalog.TRAIN, 0, 0);
            var corrupted = new LinkedHashMap<>(plan.provenance());
            corrupted.remove("optimization.candidate.0.target");
            var unavailable = new LinkedHashMap<>(plan.provenance());
            unavailable.put("optimization.selected.option.library", "/untrusted/plugin");
            assertThrows(IllegalArgumentException.class, () ->
                    WorkflowCompiler.training(defaults, context, artifact, train, valid, 1, unavailable));
            var noProvider = new LinkedHashMap<>(plan.provenance());
            noProvider.remove("optimization.selected.provider");
            var changedCatalog = new LinkedHashMap<>(plan.provenance());
            changedCatalog.put("optimization.fingerprint", "different-machine");
            try (var runtime = plan.open(TraceContext.disabled())) {
                for (var selection : List.of(block, defaults)) {
                    assertThrows(IllegalArgumentException.class, () ->
                            WorkflowCompiler.training(selection, context, artifact, train, valid, 1, noProvider));
                    var reused = WorkflowCompiler.training(selection, context, artifact, train, valid, 1, plan.provenance());
                    assertTrue(reused.reused());
                    assertEquals(plan.profile(), reused.profile());
                    for (var restored : List.of(
                            WorkflowCompiler.training(selection, context, artifact, train, valid, 1, corrupted),
                            WorkflowCompiler.training(selection, context, artifact, train, valid, 1, changedCatalog),
                            WorkflowCompiler.training(selection, context, changed, train, valid, 1, plan.provenance()))) {
                        assertEquals(plan.target(), restored.target());
                        assertFalse(restored.reused());
                        assertNull(restored.profile());
                        assertTrue(RuntimeOptimization.savedProfile(restored.provenance()).isEmpty());
                        var reports = restored.reports(runtime);
                        assertTrue(reports.stream().noneMatch(report -> report.title().equals("Compiler benchmarks")));
                        assertTrue(reports.stream().flatMap(report -> report.rows().stream())
                                .anyMatch(row -> row.equals(List.of("Selection", "Restored target without measurements"))));
                    }
                }
                var fallback = WorkflowCompiler.training(block, context, artifact, train, valid, 1, corrupted);
                var file = temp.resolve("target-only.synmodel");
                try (var runner = TrainingRunner.create(Execution.on(runtime), artifact, train, valid, RunOptions.epochs(1))) {
                    RunFiles.save(file, runner.checkpoint().withConfiguration(fallback.provenance()));
                }
                var saved = RunFiles.load(file).configuration();
                assertEquals(plan.target(), RuntimeOptimization.savedSelection(saved).orElseThrow());
                assertTrue(RuntimeOptimization.savedProfile(saved).isEmpty());
                assertFalse(saved.containsKey("optimization.candidate.count"));
            }
            assertEquals(beforeTraining, train.snapshot());
            assertEquals(beforeValidation, valid.snapshot());
            beforeValues.forEach((name, data) -> assertArrayEquals(data, artifact.state().data(name).toArray(JAVA_BYTE), name));
        }
    }

    private static Tensor squaredError(Tensor prediction, Tensor target) {
        var error = prediction.sub(target);
        return error.mul(error);
    }

    private static Model linearModel(int lanes) {
        return Model.builder().input(new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(1)))).linear(lanes).build();
    }

    private static WorkflowValue.Model zeroModel(Model definition) {
        var zero = new LinkedHashMap<String, byte[]>();
        for (var entry : definition.schema().entries()) zero.put(entry.name(), new byte[Math.toIntExact(entry.byteSize())]);
        var state = StateSnapshot.of(definition.schema(), zero);
        return new WorkflowValue.Model(ModelPreparation.inference(definition, state));
    }

    private static float[] parameter(RunCheckpoint result, String suffix) {
        var name = result.model().state().schema().entries().stream()
                .filter(entry -> entry.role() == StateRole.PARAMETER && entry.name().endsWith(suffix))
                .findFirst().orElseThrow().name();
        return result.model().state().data(name).toArray(JAVA_FLOAT_UNALIGNED);
    }

    private static WorkflowRun.Node characterBatches(WorkflowValue.Vocabulary vocabulary, long[]... rows) {
        var shape = Shape.of(3);
        var data = java.util.Arrays.stream(rows).map(row -> List.of(HostValue.longs(shape, 1, 2, 3),
                HostValue.fromNestedArray(new boolean[]{row[0] != 0, row[1] != 0, row[2] != 0}),
                HostValue.longs(shape, row))).toList();
        return new WorkflowRun.Node(new WorkflowValue.CharacterBatches(Datasets.memory(data), 1, 3, vocabulary), null, List.of(), null);
    }

    private static RunCheckpoint trainDirect(WorkflowValue model, WorkflowRun.Node train, WorkflowRun.Node valid,
                                             Map<String, String> settings) throws Exception {
        return trainDirect(model, train, valid, settings, WorkflowRun.Observer.NONE);
    }

    private static RunCheckpoint trainDirect(WorkflowValue model, WorkflowRun.Node train, WorkflowRun.Node valid,
                                             Map<String, String> settings, WorkflowRun.Observer observer) throws Exception {
        var workflow = new Workflow();
        var parameters = new LinkedHashMap<>(settings);
        parameters.put("epochs", "1");
        var block = workflow.add(WorkflowCatalog.TRAIN, 0, 0, parameters);
        var configuration = RuntimeConfiguration.cpu("xla");
        try (var runtime = Runtimes.open(configuration)) {
            var context = new WorkflowRun.Context(configuration, () -> Execution.on(runtime), Path.of("."), workflow.snapshot(),
                    Map.of(), Set.of(), Map.of(), message -> {}, Map.of(), observer);
            var source = new WorkflowRun.Node(model, null, List.of(), null);
            var result = WorkflowLearning.train(block, context, new WorkflowRun.Inputs(source, train, valid));
            return new WorkflowRun.TrainResult(result, "epochs").checkpoint();
        }
    }

    @Test void cancelledFreshTrainingDoesNotBindTheTemplateOrOpenADevice() {
        var workflow = new Workflow();
        var builder = workflow.add(WorkflowCatalog.MODEL_BUILDER, 0, 0,
                Map.of("shape", "batch features", "layers", "Dense 1"));
        var batches = workflow.add(WorkflowCatalog.BATCH_FILE, 0, 0);
        var train = workflow.add(WorkflowCatalog.TRAIN, 0, 0,
                Map.of("epochs", "1", "compiler", "XLA", "device", "CPU"));
        workflow.connect(builder.id(), "model", train.id(), 0);
        workflow.connect(batches.id(), "dataset", train.id(), 1);
        var sample = datasetNode(HostValue.floats(Shape.of(1), 2), HostValue.floats(Shape.of(1), 5));
        var progress = new java.util.ArrayList<String>();
        var observer = new WorkflowRun.Observer() {
            @Override public void checkCancelled() {
                if (progress.contains("Preparing training batches…")) throw new CancellationException("closed");
            }
        };
        assertThrows(CancellationException.class, () -> WorkflowRun.evaluate(workflow.snapshot(), Path.of("."),
                Map.of(batches.id(), sample), progress::add, Map.of(), observer, RuntimeConfiguration.defaults(),
                () -> fail("Cancelled training must not open a device.")));
        assertTrue(progress.stream().noneMatch(message -> message.startsWith("Bound model input")), progress::toString);
    }

    private static WorkflowRun.Node freshTrain(String compiler, RuntimeConfiguration configuration) {
        return freshTrain(Map.of("compiler", compiler, "device", "CPU"), configuration);
    }

    private static WorkflowRun.Node freshTrain(Map<String, String> settings, RuntimeConfiguration configuration) {
        var workflow = new Workflow();
        var builder = workflow.add(WorkflowCatalog.MODEL_BUILDER, 0, 0,
                Map.of("shape", "batch features", "layers", "Dense 1"));
        var batches = workflow.add(WorkflowCatalog.BATCH_FILE, 0, 0);
        var parameters = new LinkedHashMap<>(settings);
        parameters.put("epochs", "1");
        var train = workflow.add(WorkflowCatalog.TRAIN, 0, 0, parameters);
        workflow.connect(builder.id(), "model", train.id(), 0);
        workflow.connect(batches.id(), "dataset", train.id(), 1);
        var sample = datasetNode(HostValue.floats(Shape.of(1), 2), HostValue.floats(Shape.of(1), 5));
        return WorkflowRun.evaluate(workflow.snapshot(), Path.of("."), Map.of(batches.id(), sample), configuration).get(train.id());
    }

    @Test void showsUnavailableCompilerAttemptsWithElapsedTimeAndReason() {
        var absent = OptionalLong.empty();
        var report = WorkflowCompiler.benchmarkReport(List.of(
                new RuntimeOptimization.Attempt("XLA / METAL / Default", RuntimeOptimization.Outcome.UNAVAILABLE,
                        absent, absent, OptionalLong.of(2_500_000), "", "UnsupportedOperationException: gradient operation is unsupported"),
                new RuntimeOptimization.Attempt("IREE / CPU / O3", RuntimeOptimization.Outcome.SKIPPED,
                        absent, absent, absent, "", "tuning budget exhausted")));
        assertEquals(List.of(
                List.of("XLA / METAL / Default", "—", "—", "2.500", "Unavailable", "UnsupportedOperationException: gradient operation is unsupported"),
                List.of("IREE / CPU / O3", "—", "—", "—", "Skipped", "tuning budget exhausted")), report.rows());
    }

    private static Figure.ValuesTable report(WorkflowRun.Node node, String title) {
        return node.figures().stream().filter(Figure.ValuesTable.class::isInstance)
                .map(Figure.ValuesTable.class::cast).filter(table -> table.title().equals(title)).findFirst().orElseThrow();
    }

    private static double milliseconds(Figure.ValuesTable report, String metric) {
        return report.rows().stream().filter(row -> row.getFirst().equals(metric))
                .mapToDouble(row -> Double.parseDouble(row.getLast())).findFirst().orElseThrow();
    }

    @Test void savedModelDiagramShowsDeclaredAndOptionalPortsWithoutOpeningADevice(@TempDir Path temp) throws Exception {
        var dataType = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("items"))));
        var textType = new ValueType.Text(Shape.scalar());
        var tagsType = new ValueType.Sequence(textType);
        var data = new StructuredGraph.Port("data", dataType);
        var tags = new StructuredGraph.Port("tags", tagsType);
        var literal = new StructuredGraph.Port("literal", textType);
        var caption = new StructuredGraph.Port("caption", textType);
        var steps = List.<StructuredGraph.Step>of(
                new StructuredGraph.ValueConstant(literal, List.of("untitled"), List.of()),
                new StructuredGraph.Builtin(StructuredGraph.Kind.DEFAULT_INPUT, List.of("literal"), List.of(caption), 1, false));
        var schema = new StateSchema(List.of());
        var program = ModelProgram.structured(new StructuredGraph(
                new StructuredGraph.Block(List.of(data, tags), steps, List.of(tags, data)), schema))
                .withPortNames(List.of("examples", "labels"), List.of("returned_labels", "returned_examples"));
        Artifacts.save(temp.resolve("model.synmodel"), new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));

        var workflow = new Workflow();
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile("model.synmodel");
        workflow.update(load);
        var diagram = workflow.add(WorkflowCatalog.MODEL_DIAGRAM, 0, 0);
        workflow.connect(load.id(), "model", diagram.id(), 0);
        var results = evaluateWithoutDevice(workflow, temp, Map.of());

        var expected = List.of(
                List.of("Input", "examples", dataType.toString()),
                List.of("Input", "labels", tagsType.toString()),
                List.of("Optional input", "caption", textType.toString()),
                List.of("Output", "returned_labels", tagsType.toString()),
                List.of("Output", "returned_examples", dataType.toString()));
        assertEquals(expected, report(results.get(load.id()), "Model signature").rows());
        assertEquals(expected, report(results.get(diagram.id()), "Model signature").rows());
    }

    @Test void structuredInferenceMarksTheConnectedPortForAReorderedDescriptorMismatch() {
        var type = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(2)));
        var left = new StructuredGraph.Port("left", type);
        var right = new StructuredGraph.Port("right", type);
        var schema = new StateSchema(List.of());
        var program = ModelProgram.structured(new StructuredGraph(
                new StructuredGraph.Block(List.of(left, right), List.of(), List.of(left)), schema));
        var model = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));

        var workflow = new Workflow();
        var first = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var second = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var inference = workflow.add(WorkflowCatalog.INFERENCE, 0, 0, Map.of("input1", "right", "input2", "left"));
        workflow.connect(load.id(), "model", inference.id(), 0);
        workflow.connect(first.id(), "tensor", inference.id(), 1);
        workflow.connect(second.id(), "tensor", inference.id(), 2);

        var wrong = HostValue.ints(Shape.of(2), 1, 2);
        var correct = HostValue.floats(Shape.of(2), 1, 2);
        var modelNode = new WorkflowRun.Node(new WorkflowValue.Model(model), null, List.of(), null);
        var result = evaluateWithoutDevice(workflow, Path.of("."), Map.of(
                first.id(), tensorNode(wrong), second.id(), tensorNode(correct), load.id(), modelNode)).get(inference.id());
        assertDescriptorMismatch(result, 1, type.descriptor(), wrong.descriptor());
    }

    @ParameterizedTest(name = "Saved shared-batch inference on {0}")
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void predictsTwoBatchSizesFromASavedModelAndLimitsBothNamedInputs(String provider, @TempDir Path temp) throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("items"));
        var left = Tensor.input(DataType.FLOAT32, shape);
        var right = Tensor.input(DataType.FLOAT32, shape);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(left.sub(right))).withInputs(List.of(left, right)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("left", "right"), List.of("difference"));
        Artifacts.save(temp.resolve("shared-batch.synmodel"), new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));

        var workflow = new Workflow();
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile("shared-batch.synmodel");
        workflow.update(load);
        var leftInput = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var rightInput = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var full = workflow.add(WorkflowCatalog.INFERENCE, 0, 0, Map.of("input1", "right", "input2", "left"));
        var limited = workflow.add(WorkflowCatalog.INFERENCE, 0, 0, Map.of("input1", "right", "input2", "left", "maxSamples", "2"));
        for (var inference : List.of(full, limited)) {
            workflow.connect(load.id(), "model", inference.id(), 0);
            workflow.connect(rightInput.id(), "tensor", inference.id(), 1);
            workflow.connect(leftInput.id(), "tensor", inference.id(), 2);
        }

        var nodes = WorkflowRun.evaluate(workflow.snapshot(), temp, Map.of(
                leftInput.id(), tensorNode(HostValue.floats(Shape.of(4), 8, 6, 9, 7)),
                rightInput.id(), tensorNode(HostValue.floats(Shape.of(4), 1, 2, 3, 4))), RuntimeConfiguration.cpu(provider));
        var loaded = nodes.get(load.id());
        assertNull(loaded.error(), loaded::error);
        var declared = new ValueType.Tensor(left.descriptor()).toString();
        assertEquals(List.of(List.of("Input", "left", declared), List.of("Input", "right", declared),
                List.of("Output", "difference", declared)), report(loaded, "Model signature").rows());

        var fullResult = nodes.get(full.id());
        assertNull(fullResult.error(), fullResult::error);
        var all = WorkflowModels.tensor(fullResult.output("prediction"));
        assertEquals(Shape.of(4), all.descriptor().shape());
        assertArrayEquals(new float[]{7, 4, 6, 3}, all.toFloatArray());

        var limitedResult = nodes.get(limited.id());
        assertNull(limitedResult.error(), limitedResult::error);
        var firstTwo = WorkflowModels.tensor(limitedResult.output("prediction"));
        assertEquals(Shape.of(2), firstTwo.descriptor().shape());
        assertArrayEquals(new float[]{7, 4}, firstTwo.toFloatArray());
        var used = WorkflowModels.tensor(limitedResult.output("usedInputs"));
        assertEquals(Shape.of(2), used.descriptor().shape());
        assertArrayEquals(new float[]{8, 6}, used.toFloatArray());
    }

    @ParameterizedTest(name = "Saved runtime reshape inference on {0}")
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void predictsDifferentReshapesFromTheSameInputDescriptors(String provider, @TempDir Path temp) throws Exception {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var reshaped = RuntimeShapeOps.reshape(values, sizes, false);
        var firstRow = reshaped.select(0, 0).sum();
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(reshaped, firstRow)).withInputs(List.of(values, sizes)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("values", "sizes"), List.of("reshaped", "first_row_sum"));
        Artifacts.save(temp.resolve("reshape.synmodel"), new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));

        var workflow = new Workflow();
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0).withFile("reshape.synmodel");
        workflow.update(load);
        var dataInput = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var squareSizes = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var rowSizes = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var square = workflow.add(WorkflowCatalog.INFERENCE, 0, 0);
        var row = workflow.add(WorkflowCatalog.INFERENCE, 0, 0);
        workflow.connect(squareSizes.id(), "tensor", square.id(), 2);
        workflow.connect(rowSizes.id(), "tensor", row.id(), 2);
        for (var inference : List.of(square, row)) {
            workflow.connect(load.id(), "model", inference.id(), 0);
            workflow.connect(dataInput.id(), "tensor", inference.id(), 1);
        }

        var data = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        var nodes = WorkflowRun.evaluate(workflow.snapshot(), temp, Map.of(dataInput.id(), tensorNode(data),
                squareSizes.id(), tensorNode(HostValue.longs(Shape.of(2), 2, 2)),
                rowSizes.id(), tensorNode(HostValue.longs(Shape.of(2), 1, 4))), RuntimeConfiguration.cpu(provider));

        assertReshapedPrediction(nodes.get(square.id()), Shape.of(2, 2), 3f);
        assertReshapedPrediction(nodes.get(row.id()), Shape.of(1, 4), 10f);
    }

    private static void assertReshapedPrediction(WorkflowRun.Node result, Shape shape, float firstRowSum) {
        assertNull(result.error(), result::error);
        var prediction = WorkflowModels.tensor(result.output("prediction"));
        assertEquals(shape, prediction.descriptor().shape());
        assertArrayEquals(new float[]{1, 2, 3, 4}, prediction.toFloatArray());
        var sum = WorkflowModels.tensor(result.output("prediction2"));
        assertEquals(Shape.scalar(), sum.descriptor().shape());
        assertArrayEquals(new float[]{firstRowSum}, sum.toFloatArray());
    }

    @Test void batchLimitCannotHideOrCreateConflictsOnASharedInferenceDimension() {
        var extent = new DynamicDimension("items");
        var leading = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(extent));
        var trailing = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(1), extent));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(leading, trailing)).withInputs(List.of(leading, trailing)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of());
        var model = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));

        var workflow = new Workflow();
        var left = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var right = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var inference = workflow.add(WorkflowCatalog.INFERENCE, 0, 0, Map.of("maxSamples", "2"));
        workflow.connect(load.id(), "model", inference.id(), 0);
        workflow.connect(left.id(), "tensor", inference.id(), 1);
        workflow.connect(right.id(), "tensor", inference.id(), 2);
        var modelNode = new WorkflowRun.Node(new WorkflowValue.Model(model), null, List.of(), null);
        var first = tensorNode(HostValue.floats(Shape.of(4), 1, 2, 3, 4));
        for (int width : List.of(2, 4)) {
            var second = tensorNode(HostValue.floats(Shape.of(1, width), new float[width]));
            var result = evaluateWithoutDevice(workflow, Path.of("."), Map.of(
                    left.id(), first, right.id(), second, load.id(), modelNode)).get(inference.id());
            assertEquals(-1, result.failedInput());
            assertTrue(result.error().contains("items"), result::error);
        }
    }

    @Test void frozenValidationRejectsSharedExtentConflictBeforeCompilerSelection() {
        var extent = new DynamicDimension("items");
        var features = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(1), extent));
        var trainTarget = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        var validationTarget = Tensor.input(features.descriptor());
        var weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var states = Map.of("weight", weight);
        var loss = features.sum().mul(weight).sub(trainTarget.sum());
        var step = TrainingStep.capture(new TrainingRequest(loss, List.of(features, trainTarget), schema, states, List.of("weight")),
                new Sgd(.1));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(features.mul(weight))).withInputs(List.of(features, weight)),
                schema, states, Map.of());
        var evaluation = StateCapture.capture(CaptureRequest.forward(List.of(
                        features.mul(weight).sub(validationTarget).sum(), Tensor.scalar(ScalarValue.int64(1))))
                .withInputs(List.of(features, validationTarget, weight)), schema, states, Map.of());
        var program = new ModelProgram(inference, Optional.of(step), Map.of(),
                Optional.of(new EvaluationProgram(evaluation, List.of("loss"))));
        var model = new ModelArtifact(program, step.initialState(StateSnapshot.of(schema, Map.of("weight", new byte[Float.BYTES]))));

        var workflow = new Workflow();
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var trainData = workflow.add(WorkflowCatalog.BATCH_FILE, 0, 0);
        var validData = workflow.add(WorkflowCatalog.BATCH_FILE, 0, 0);
        var train = workflow.add(WorkflowCatalog.TRAIN, 0, 0, Map.of("compiler", "XLA", "autotune", "On"));
        workflow.connect(load.id(), "model", train.id(), 0);
        workflow.connect(trainData.id(), "dataset", train.id(), 1);
        workflow.connect(validData.id(), "dataset", train.id(), 2);
        var modelNode = new WorkflowRun.Node(new WorkflowValue.Model(model), null, List.of(), null);
        var sample = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        var trainNode = datasetNode(sample, HostValue.floats(Shape.of(1), 0));
        var validNode = datasetNode(sample, HostValue.floats(Shape.of(2), 0, 0));
        var result = WorkflowRun.evaluate(workflow.snapshot(), Path.of("."),
                Map.of(load.id(), modelNode, trainData.id(), trainNode, validData.id(), validNode),
                message -> {
                    if (message.startsWith("Autotuning ") || message.startsWith("Benchmarking "))
                        fail("The conflicting validation source must not reach compiler selection.");
                }, Map.of(), WorkflowRun.Observer.NONE, RuntimeConfiguration.defaults(),
                () -> fail("The conflicting validation source must not open a device."))
                .get(train.id());
        assertEquals(2, result.failedInput());
        assertTrue(result.error().contains("EVALUATION"), result::error);
        assertTrue(result.error().contains("items"), result::error);
    }

    @Test void freshTrainingRejectsSharedExtentsWithoutSelectingACompilerOrReadingDeclaredBatches() throws Exception {
        var extent = new DynamicDimension("items");
        var shape = Shape.ofDimensions(new StaticDimension(1), extent, new StaticDimension(1));
        var definition = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, shape))
                .named("projection").linear(1, false).build();
        var model = zeroModel(definition);
        var features = HostValue.floats(Shape.of(4, 1), 1, 2, 3, 4);
        var target = HostValue.floats(Shape.of(2, 1), 0, 0);
        var workflow = new Workflow();
        var configuration = RuntimeConfiguration.cpu("xla").option("workers", "1");
        var block = workflow.add(WorkflowCatalog.TRAIN, 0, 0, Map.of("compiler", "XLA", "autotune", "On"));
        var context = new WorkflowRun.Context(configuration, () -> fail("Rejected batches must not open the default device."),
                Path.of("."), workflow.snapshot(), Map.of(), Set.of(), Map.of(), message -> {
                    if (message.startsWith("Autotuning ") || message.startsWith("Benchmarking "))
                        fail("Rejected batches must not reach compiler selection.");
                }, Map.of(), WorkflowRun.Observer.NONE);
        var source = new WorkflowRun.Node(model, null, List.of(), null);
        var conflicting = datasetNode(features, target);
        var matching = datasetNode(features, features);
        var training = assertThrows(WorkflowRun.InputMismatch.class,
                () -> WorkflowLearning.train(block, context, new WorkflowRun.Inputs(source, conflicting, null)));
        assertTrue(training.getMessage().contains("TRAINING") && training.getMessage().contains("items"), training::getMessage);
        var evaluation = assertThrows(WorkflowRun.InputMismatch.class,
                () -> WorkflowLearning.train(block, context, new WorkflowRun.Inputs(source, matching, conflicting)));
        assertTrue(evaluation.getMessage().contains("EVALUATION") && evaluation.getMessage().contains("items"), evaluation::getMessage);

        var unread = Datasets.<List<HostValue>>indexed(1, "conflicting-extent",
                (index, scope) -> fail("Input admission must not read a batch."));
        var output = definition.outputDescriptor();
        var artifact = ModelPreparation.training(definition, model.model().state(),
                new ModelPreparation.Objective(0, output, (p, t) -> squaredError(p, t).mean(), Map.of()),
                Optional.empty(), new Sgd(.125), false, Optional.empty());
        try (var batch = BatchSources.lazy(unread).sampleDescriptors(List.of(features.descriptor(), target.descriptor()))
                .batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            var before = batch.snapshot();
            assertThrows(RunValidation.SignatureMismatch.class,
                    () -> RunValidation.validate(artifact.program(), batch, null, RunOptions.epochs(1)));
            assertEquals(before, batch.snapshot());
        }
    }

    private static WorkflowRun.Node datasetNode(HostValue sample, HostValue target) {
        var dataset = Datasets.memory(List.of(new WorkflowValue.Sample(sample, target)));
        return new WorkflowRun.Node(new WorkflowValue.DatasetValue(dataset, 1, 0, List.of()), null, List.of(), null);
    }

    private static void assertDescriptorMismatch(WorkflowRun.Node result, int port, TensorDescriptor expected,
                                                 TensorDescriptor actual) {
        assertEquals(port, result.failedInput());
        assertTrue(result.error().contains(expected.toString()), result::error);
        assertTrue(result.error().contains(actual.toString()), result::error);
    }

    @Test void batchLimitRejectsFixedSymbolicExtentBeforeOpeningOrUploadingState() {
        var batch = new DynamicDimension("batch");
        var data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch));
        var bias = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("bias", StateRole.BUFFER, bias.descriptor())));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(data.add(bias))).withInputs(List.of(bias, data)),
                schema, Map.of("bias", bias), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of(batch, 4L));
        var model = new ModelArtifact(program, StateSnapshot.of(schema, Map.of("bias", new byte[Float.BYTES])));

        var workflow = new Workflow();
        var input = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var load = workflow.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var inference = workflow.add(WorkflowCatalog.INFERENCE, 0, 0, Map.of("maxSamples", "2"));
        workflow.connect(load.id(), "model", inference.id(), 0);
        workflow.connect(input.id(), "tensor", inference.id(), 1);
        var supplied = WorkflowData.tensor(HostValue.floats(Shape.of(4), 1, 2, 3, 4), "Features");
        var modelNode = new WorkflowRun.Node(new WorkflowValue.Model(model), null, List.of(), null);
        var result = evaluateWithoutDevice(workflow, Path.of("."), Map.of(input.id(), supplied, load.id(), modelNode))
                .get(inference.id());
        assertEquals("The model needs a variable leading batch dimension to limit the number of samples.", result.error());
    }

    @Test void unavailableDeviceIsReportedToComputeBlocksButNotModelMaterialization() {
        var workflow = new Workflow();
        var builder = workflow.add(WorkflowCatalog.MODEL_BUILDER, 0, 0,
                Map.of("shape", "batch 2", "layers", "ReLU"));
        var tensor = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var first = workflow.add(WorkflowCatalog.INFERENCE, 0, 0);
        var second = workflow.add(WorkflowCatalog.INFERENCE, 0, 0);
        for (var inference : List.of(first, second)) {
            workflow.connect(builder.id(), "model", inference.id(), 0);
            workflow.connect(tensor.id(), "tensor", inference.id(), 1);
        }
        var attempts = new AtomicInteger();
        var cached = Map.of(tensor.id(), tensorNode(HostValue.floats(Shape.of(1, 2), 1, 2)));
        var results = WorkflowRun.evaluate(workflow.snapshot(), Path.of("."), cached, message -> {}, Map.of(),
                WorkflowRun.Observer.NONE, RuntimeConfiguration.defaults(), () -> {
                    attempts.incrementAndGet();
                    throw new IllegalStateException("Backend unavailable");
                });
        assertNull(results.get(builder.id()).error());
        assertEquals("Backend unavailable", results.get(first.id()).error());
        assertEquals("Backend unavailable", results.get(second.id()).error());
        assertEquals(1, attempts.get());
    }

    private static Map<String, WorkflowRun.Node> evaluateWithoutDevice(Workflow workflow, Path base,
                                                                      Map<String, WorkflowRun.Node> cached) {
        return WorkflowRun.evaluate(workflow.snapshot(), base, cached, message -> {}, Map.of(),
                WorkflowRun.Observer.NONE, RuntimeConfiguration.defaults(), () -> fail("This workflow must not open a device."));
    }

    @Test void inferenceLimitsTheInputBatchWhenTheModelSupportsIt() {
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var model = graph.add(WorkflowCatalog.MODEL_BUILDER, 0, 0,
                Map.of("shape", "0 2", "layers", "ReLU"));
        var inference = graph.add(WorkflowCatalog.INFERENCE, 0, 0, Map.of("maxSamples", "2"));
        graph.connect(model.id(), "model", inference.id(), 0);
        graph.connect(input.id(), "tensor", inference.id(), 1);
        var view = graph.add(WorkflowCatalog.PREDICTION_VIEW, 0, 0, Map.of("mode", "Regression"));
        graph.connect(inference.id(), "prediction", view.id(), 0);
        graph.connect(inference.id(), "usedInputs", view.id(), 2);
        var features = HostValue.floats(Shape.of(4, 2), 1, -2, 3, 4, 5, 6, 7, 8);
        var cache = Map.of(input.id(), WorkflowData.tensor(features, "Test input"));

        var nodes = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, cache);
        assertEquals(Map.of(0, new ModelEditor.InputFeatures("Table to Tensor → Tensor", Shape.of(4, 2))),
                new ModelInputSources(graph.snapshot(), nodes).find(model.id(), List.of("features")));
        var result = nodes.get(inference.id());
        assertNull(result.error());
        var prediction = WorkflowModels.tensor(result.output("prediction"));
        assertEquals(Shape.of(2, 2), prediction.descriptor().shape());
        assertArrayEquals(new float[]{1, 0, 3, 4}, prediction.toFloatArray());
        var displayed = assertInstanceOf(Figure.ValuesTable.class, nodes.get(view.id()).figures().getFirst());
        assertEquals(2, displayed.rows().size());
        assertEquals(List.of("1", "1", "-2", "1", "0"), displayed.rows().getFirst());

        graph.update(inference.withParameters(Map.of("maxSamples", "8")));
        result = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, cache).get(inference.id());
        assertNull(result.error());
        assertEquals(Shape.of(4, 2), WorkflowModels.tensor(result.value()).descriptor().shape());

        graph.update(model.withParameters(Map.of("shape", "4 2", "layers", "ReLU")));
        graph.update(inference);
        result = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, cache).get(inference.id());
        assertTrue(result.error().contains("variable leading batch dimension"));
    }

    @Test void evaluatePlotsOneTargetThroughTheFinalPartialBatchAndReportsAllTargets() {
        int count = 4100;
        var rows = IntStream.range(0, count).mapToObj(i -> new WorkflowValue.Sample(
                HostValue.floats(Shape.of(2), 1, i),
                HostValue.floats(Shape.of(2), 1, i + .5f))).toList();
        var data = new WorkflowValue.DatasetValue(Datasets.memory(rows), 1024, 0, List.of());
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.DATASET_INPUT, 0, 0);
        var model = graph.add(WorkflowCatalog.MODEL_BUILDER, 0, 0, Map.of("layers", "ReLU"));
        var evaluate = graph.add(WorkflowCatalog.EVALUATE, 0, 0, Map.of("plottedTarget", "2"));
        graph.connect(model.id(), "model", evaluate.id(), 0);
        graph.connect(input.id(), "dataset", evaluate.id(), 1);
        var result = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES,
                Map.of(input.id(), new WorkflowRun.Node(data, null, List.of(), null))).get(evaluate.id());
        assertNull(result.error());
        var metrics = assertInstanceOf(Figure.ValuesTable.class, result.figures().getFirst());
        assertEquals(List.of("Mean squared error", WorkflowBasic.format(.125)), metrics.rows().get(1));
        assertEquals(List.of("Mean absolute error", WorkflowBasic.format(.25)), metrics.rows().get(2));
        var plot = assertInstanceOf(Figure.PlotLines.class, result.figures().getLast());
        assertEquals("Target 2", plot.yLabel());
        assertEquals(4096, plot.x().length);
        assertEquals(1, plot.x()[0]);
        assertEquals(count, plot.x()[plot.x().length - 1]);
        for (int i = 0; i < plot.x().length; i++) {
            assertEquals(plot.x()[i] - .5, plot.y()[0][i]);
            assertEquals(plot.x()[i] - 1, plot.y()[1][i]);
        }
    }

    @Test void trainContinuesFromItsLastCompletedRunInMemory() throws Exception {
        var path = EXAMPLES.resolve("tabular-regression.workflow.json");
        var graph = Workflow.read(path);
        var block = graph.block("train");
        var options = new java.util.LinkedHashMap<>(block.parameters());
        options.put("epochs", "4");
        graph.update(block.withParameters(options));
        var first = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of()).get("train");
        assertNull(first.error());

        var previous = new WorkflowRun.TrainResult(first, "epochs");
        options.put("epochs", "12");
        graph.update(block.withParameters(options));
        var continued = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of(), status -> {},
                Map.of("train", previous)).get("train");
        assertNull(continued.error());
        var next = new WorkflowRun.TrainResult(continued, "epochs");
        assertEquals(12, WorkflowLearning.completedEpochs(next.checkpoint()));
        var timings = report(continued, "Training timing");
        double before = milliseconds(report(first, "Training timing"), "Total training + validation (ms)");
        double latest = milliseconds(report(continued, "Latest training run"), "Training + validation this run (ms)");
        double total = milliseconds(timings, "Total training + validation (ms)");
        assertEquals(before + latest, total, .002);
        assertEquals(total / 12, milliseconds(timings, "Average per completed epoch (ms)"), .001);
        assertTrue(timings.rows().contains(List.of("Epochs completed during measurement", "1–12")));
        var chart = assertInstanceOf(Figure.PlotLines.class, continued.figures().getFirst());
        assertEquals(new Figure.DomainMarker(4.5, "Resumed after epoch 4"), chart.marker());
        assertEquals(previous.checkpoint().metrics().lossHistory(), next.checkpoint().metrics().lossHistory().subList(0, 4));

        var reference = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of()).get("train");
        assertNull(reference.error());
        var expected = new WorkflowRun.TrainResult(reference, "epochs").checkpoint();
        assertEquals(expected.metrics().lossHistory(), next.checkpoint().metrics().lossHistory());
        for (var entry : expected.model().state().schema().entries())
            assertEquals(-1, expected.model().state().data(entry.name()).mismatch(next.checkpoint().model().state().data(entry.name())), entry.name());

        var sameTarget = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of(), status -> {},
                Map.of("train", next)).get("train");
        assertTrue(sameTarget.value() == continued.value());
        assertEquals(continued.outlets(), sameTarget.outlets());
        assertTrue(report(sameTarget, "Latest training run").rows().contains(List.of("New training batches", "0")));
        assertEquals(0, milliseconds(report(sameTarget, "Latest training run"), "Training + validation this run (ms)"));
        assertEquals(timings, report(sameTarget, "Training timing"));

        graph.update(graph.block("trainBatch").withParameters(Map.of("size", "8")));
        var changed = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of(), status -> {},
                Map.of("train", next)).get("train");
        assertTrue(changed.error().contains("Training data must match"));
    }

    @Test void reloadsCheckpointFromDiskAndPreservesTheExactTrainingTrajectory(@TempDir Path temp) throws Exception {
        var source = EXAMPLES.resolve("tabular-regression.workflow.json");
        var graph = Workflow.read(source);
        var training = graph.block("train");
        var options = new java.util.LinkedHashMap<>(training.parameters());
        options.put("epochs", "4");
        graph.update(training.withParameters(options));
        var demo = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of());
        demo.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));

        var checkpointPath = temp.resolve("after-four.synmodel");
        write(checkpointPath, demo.get("train"));
        var saved = RunFiles.load(checkpointPath);
        assertEquals(4, WorkflowLearning.completedEpochs(saved));

        options.put("epoch", "32");
        graph.update(training.withParameters(options).withFile(checkpointPath.toString()));
        graph.remove("builder");
        var legacy = temp.resolve("direct-checkpoint.workflow.json");
        Workflow.write(legacy, graph.snapshot());
        graph = Workflow.read(legacy);
        assertTrue(graph.block("train").file().isBlank());
        assertEquals(WorkflowLearning.RESUME_RUN, graph.block("train").parameters().get(WorkflowLearning.RUN_MODE));
        var wire = graph.incoming("train", 0);
        assertEquals(WorkflowCatalog.LOAD_MODEL, graph.block(wire.from()).kind());
        assertEquals("model", wire.output());
        var partial = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of(), message -> {}, Map.of(), new WorkflowRun.Observer() {
            @Override public void trainingStarted(Workflow.Block block, WorkflowLearning.LiveLoss loss) {
                loss.stopAfterEpoch().run();
            }
        });
        assertTrue(partial.get("train").trainingStopped());
        assertFalse(partial.containsKey("infer"));
        var stopped = new WorkflowRun.TrainResult(partial.get("train"), "epoch");
        assertEquals(saved.metrics().lossHistory(), stopped.checkpoint().metrics().lossHistory());
        var trainingEvents = new ArrayList<String>();
        var resumed = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of(), message -> {}, Map.of("train", stopped), new WorkflowRun.Observer() {
            private WorkflowLearning.LiveLoss live;

            @Override public void blockStarted(Workflow.Block block) {
                if (block.kind() == WorkflowCatalog.TRAIN) trainingEvents.add("start");
            }

            @Override public void trainingStarted(Workflow.Block block, WorkflowLearning.LiveLoss loss) {
                assertEquals("train", block.id());
                var history = loss.history().get();
                assertEquals(saved.metrics().lossHistory(), history);
                assertEquals(32, loss.target());
                assertEquals(List.of("Train", "Validation"), loss.plot(history).names());
                assertEquals(new Figure.DomainMarker(4.5, "Resumed after epoch 4"), loss.plot(history).marker());
                live = loss;
                trainingEvents.add("history");
            }

            @Override public void blockFinished(Workflow.Block block, WorkflowRun.Node result) {
                if (block.kind() != WorkflowCatalog.TRAIN) return;
                var history = live.history().get();
                var livePlot = live.plot(history);
                var finalPlot = assertInstanceOf(Figure.PlotLines.class, result.figures().getFirst());
                assertArrayEquals(finalPlot.x(), livePlot.x());
                assertArrayEquals(finalPlot.y()[0], livePlot.y()[0]);
                assertArrayEquals(finalPlot.y()[1], livePlot.y()[1]);
                trainingEvents.add("finish");
            }
        });
        assertEquals(List.of("start", "history", "finish"), trainingEvents);
        resumed.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));

        var loaded = WorkflowModels.model(resumed.get(wire.from()).value());
        assertEquals(4, WorkflowLearning.completedEpochs(loaded.checkpoint()));
        assertEquals(saved.model().program(), loaded.model().program());
        var chart = (Figure.PlotLines) resumed.get("train").figures().getFirst();
        assertEquals(32, chart.x().length);
        for (int i = 0; i < chart.x().length; i++) assertEquals(i + 1, chart.x()[i]);
        assertEquals(new Figure.DomainMarker(4.5, "Resumed after epoch 4"), chart.marker());
        var outputPath = temp.resolve("continued.synmodel");
        write(outputPath, resumed.get("train"));
        var continued = RunFiles.load(outputPath);
        assertEquals(saved.metrics().lossHistory(), continued.metrics().lossHistory().subList(0, 4));
        assertEquals(32 * 8, continued.progress().completedBatches());
        assertEquals(saved.model().program().inputNames(), continued.model().program().inputNames());

        var reference = Workflow.read(source);
        var baseline = WorkflowRun.evaluate(reference.snapshot(), EXAMPLES, Map.of());
        baseline.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));
        var expected = ((WorkflowValue.Checkpoint) baseline.get("train").output("checkpoint")).run();
        assertEquals(expected.metrics().lossHistory(), continued.metrics().lossHistory());
        assertEquals(expected.model().state().schema(), continued.model().state().schema());
        for (var entry : expected.model().state().schema().entries())
            assertEquals(-1, expected.model().state().data(entry.name()).mismatch(continued.model().state().data(entry.name())), entry.name());

        options.put("epoch", "4");
        graph.update(graph.block("train").withParameters(options));
        var noAdvance = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of());
        assertTrue(noAdvance.get("train").error().contains("4 completed epochs"));
        options.put("epoch", "32");
        graph.update(graph.block("train").withParameters(options));
        graph.update(graph.block("trainBatch").withParameters(Map.of("size", "8")));
        var mismatched = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of());
        assertTrue(mismatched.get("train").error().contains("Training data must match"));
        assertEquals(saved.metrics().lossHistory(), RunFiles.load(checkpointPath).metrics().lossHistory());
    }

    @Test void subworkflowReturnsNamedImageAndTensorAndCnnRuns(@TempDir Path temp) throws Exception {
        var result = example("image-workflow");
        var source = (WorkflowValue.Image) result.get("image").value();
        var prepared = (WorkflowValue.Image) result.get("prepare").output("value");
        assertEquals(64, source.image().getWidth());
        assertEquals(32, prepared.image().getWidth());
        assertEquals(255, prepared.image().getRGB(16, 16) >>> 24);
        assertEquals(Shape.of(1, 3, 32, 32), WorkflowModels.tensor(result.get("prepare").output("value2")).descriptor().shape());
        assertEquals(Shape.of(1, 32, 32, 3), WorkflowModels.tensor(result.get("inspect").value()).descriptor().shape());
        assertEquals(Shape.of(1, 3), WorkflowModels.tensor(result.get("infer").value()).descriptor().shape());
        assertInstanceOf(Figure.AuthoredNetwork.class, result.get("diagram").figures().getFirst());
        var detections = (Figure.ValuesTable) result.get("nms").figures().getFirst();
        assertEquals(List.of("1", "3"), detections.rows().stream().map(row -> row.get(1)).toList());
        var image = temp.resolve("annotated.png");
        write(image, result.get("output"));
        assertEquals(32, ImageIO.read(image.toFile()).getWidth());
    }

    @Test void nestedWorkflowForwardsOnlyTheSelectedOutputsPreview(@TempDir Path temp) throws Exception {
        var tables = new Workflow();
        for (String name : List.of("first", "second")) {
            Files.writeString(temp.resolve(name + ".csv"), name + "\n1\n");
            var csv = tables.add(WorkflowCatalog.CSV_INPUT, 0, 0);
            tables.update(csv.withFile(name + ".csv"));
            var output = tables.add(WorkflowCatalog.WORKFLOW_OUTPUT, 0, 0, Map.of("name", name));
            tables.connect(csv.id(), "table", output.id(), 0);
        }
        Workflow.write(temp.resolve("tables.workflow.json"), tables.snapshot());

        var passthrough = new Workflow();
        var input = passthrough.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 0);
        var output = passthrough.add(WorkflowCatalog.WORKFLOW_OUTPUT, 0, 0);
        passthrough.connect(input.id(), "value", output.id(), 0);
        Workflow.write(temp.resolve("passthrough.workflow.json"), passthrough.snapshot());

        var parent = new Workflow();
        var both = parent.add(WorkflowCatalog.SUBWORKFLOW, 0, 0, Map.of("outputName", "first", "outputName2", "second"));
        parent.update(both.withFile("tables.workflow.json"));
        var selected = parent.add(WorkflowCatalog.SUBWORKFLOW, 0, 0);
        parent.update(selected.withFile("passthrough.workflow.json"));
        parent.connect(both.id(), "value2", selected.id(), 0);

        var results = WorkflowRun.evaluate(parent.snapshot(), temp, Map.of());
        var first = results.get(both.id());
        var second = results.get(selected.id());
        assertNull(first.error());
        assertNull(second.error());
        assertEquals(2, first.figures().size());
        assertEquals(List.of("second"), ((WorkflowValue.Table) second.value()).columns());
        assertEquals(List.of(first.figures().get(1)), second.figures());
    }

    @Test void csvPreservesQuotedValuesAndProducesSampledMelFeatures(@TempDir Path temp) throws Exception {
        var result = example("csv-mel-features");
        assertEquals(8000, result.get("signal").samples().signal().sampleRate());
        var mel = WorkflowModels.tensor(result.get("mel").value());
        assertEquals(DataType.FLOAT64, mel.descriptor().dataType());
        assertEquals(DataType.FLOAT64, WorkflowModels.tensor(result.get("inspect").value()).descriptor().dataType());
        assertEquals(12, ((io.github.pho001.synaptik.tensor.shape.StaticDimension) mel.descriptor().shape().dimension(-1)).size());
        write(temp.resolve("tone.csv"), result.get("export"));
        var file = temp.resolve("quotes.csv");
        Files.writeString(file, "sample,notes\r\n1,\"a,\"\"b\"\"\nsecond line\"\r\n");
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.CSV_INPUT, 0, 0);
        graph.update(input.withFile("quotes.csv"));
        var output = graph.add(WorkflowCatalog.CSV_EXPORT, 0, 0);
        graph.connect(input.id(), "table", output.id(), 0);
        var read = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        assertNull(read.get(input.id()).error());
        var table = (WorkflowValue.Table) read.get(input.id()).value();
        assertEquals(List.of("1", "a,\"b\"\nsecond line"), table.rows().getFirst());
        var exported = temp.resolve("roundtrip.csv");
        write(exported, read.get(output.id()));
        graph.update(input.withFile("roundtrip.csv"));
        assertEquals(table, WorkflowRun.evaluate(graph.snapshot(), temp, Map.of()).get(input.id()).value());
    }

    @Test void labelledTextPadsToFixedLengthAndFeatureScalingSelectsAnAxis(@TempDir Path temp) throws Exception {
        Files.writeString(temp.resolve("text.txt"), "zeta\tahoj světe\nalfa\tahoj\n");
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.DATASET_INPUT, 0, 0,
                Map.of("mode", "Text", "textLabel", "Label + tab + text", "classes", "2"));
        graph.update(input.withFile("text.txt"));
        var batch = graph.add(WorkflowCatalog.DATASET_BATCH, 0, 0, Map.of("padding", "Zero pad", "size", "2"));
        var scale = graph.add(WorkflowCatalog.FEATURE_SCALING, 0, 0,
                Map.of("indices", "1", "offsets", "1", "scales", "2"));
        graph.connect(input.id(), "dataset", batch.id(), 0);
        graph.connect(batch.id(), "features", scale.id(), 0);
        var results = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));
        assertEquals(List.of("alfa", "zeta"), ((WorkflowValue.DatasetValue) results.get(input.id()).value()).labels());
        assertArrayEquals(new float[]{1, 2, 1, 0}, WorkflowModels.tensor(results.get(batch.id()).value()).toFloatArray());
        var targets = WorkflowModels.tensor(results.get(batch.id()).output("targets"));
        assertArrayEquals(new float[]{0, 1, 1, 0}, targets.toFloatArray());
        assertArrayEquals(new float[]{2, -2}, WorkflowModels.tensor(results.get(scale.id()).value()).toFloatArray());
    }

    @ParameterizedTest(name = "Feature scaling precision on {0}")
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void featureScalingPreservesFloatingPrecision(String provider, @TempDir Path temp) {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 0);
        double epsilon = 0x1p-40;
        var coefficient = Double.toString(1 + epsilon);
        var scale = graph.add(WorkflowCatalog.FEATURE_SCALING, 0, 0, Map.of(
                "indices", "2,0", "offsets", coefficient + ",1", "scales", "2," + coefficient));
        var identity = graph.add(WorkflowCatalog.FEATURE_SCALING, 0, 0);
        graph.connect(source.id(), "value", scale.id(), 0);
        graph.connect(scale.id(), "tensor", identity.id(), 0);
        var shape = Shape.of(1, 3);
        var configuration = RuntimeConfiguration.cpu(provider);
        for (var input : List.of(HostValue.floats(shape, 3, 99, 1),
                HostValue.doubles(shape, 3, 99, 1 + 2 * epsilon),
                HostValue.ints(shape, 3, 99, 1), HostValue.longs(shape, 3, 99, 1))) {
            boolean wide = input.descriptor().dataType() == DataType.FLOAT64;
            var expected = wide ? DataType.FLOAT64 : DataType.FLOAT32;
            var cache = Map.of(source.id(), WorkflowData.tensor(input, "Features"));
            var inferred = new WorkflowDTypes(graph, cache);
            var results = WorkflowRun.evaluate(graph.snapshot(), temp, cache, configuration);
            var actual = new WorkflowDTypes(graph, results);
            for (var block : List.of(scale, identity)) {
                var node = results.get(block.id());
                assertNull(node.error());
                var value = WorkflowModels.tensor(node.output("tensor"));
                assertEquals(Shape.of(1, 2), value.descriptor().shape());
                assertEquals(expected, value.descriptor().dataType());
                if (wide) assertArrayEquals(new double[]{2 * epsilon, 2 + 2 * epsilon}, value.toDoubleArray());
                else assertArrayEquals(new float[]{0, 2}, value.toFloatArray());
                assertEquals(expected.name(), inferred.outputName(block.id(), "tensor"));
                assertEquals(expected.name(), actual.outputName(block.id(), "tensor"));
            }
        }
    }

    @Test void scalingParameterWidthsMustMatchTheSelectedColumns(@TempDir Path temp) {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 0);
        var wrongWidth = graph.add(WorkflowCatalog.FEATURE_SCALING, 0, 0, Map.of("indices", "0", "offsets", "1,2"));
        var unequal = graph.add(WorkflowCatalog.FEATURE_SCALING, 0, 0, Map.of("offsets", "1,2", "scales", "2"));
        graph.connect(source.id(), "value", wrongWidth.id(), 0);
        graph.connect(source.id(), "value", unequal.id(), 0);
        var input = HostValue.doubles(Shape.of(1, 2), 3, 5);
        var results = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of(source.id(), WorkflowData.tensor(input, "Features")));
        assertTrue(results.get(wrongWidth.id()).error().contains("one per selected feature"));
        assertTrue(results.get(unequal.id()).error().contains("equal lengths"));
    }

    @Test void imageDatasetUsesFolderLabelsAndBatchesChannelsFirst(@TempDir Path temp) throws Exception {
        for (String label : List.of("alfa", "zeta")) {
            var directory = Files.createDirectory(temp.resolve(label));
            Files.copy(EXAMPLES.resolve("data/shapes.png"), directory.resolve("example.png"));
        }
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.DATASET_INPUT, 0, 0,
                Map.of("mode", "Images", "width", "6", "height", "4", "classes", "2"));
        graph.update(input.withFile("."));
        var batch = graph.add(WorkflowCatalog.DATASET_BATCH, 0, 0, Map.of("size", "2"));
        graph.connect(input.id(), "dataset", batch.id(), 0);
        var results = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));
        assertEquals(Shape.of(2, 3, 4, 6), WorkflowModels.tensor(results.get(batch.id()).value()).descriptor().shape());
        var targets = WorkflowModels.tensor(results.get(batch.id()).output("targets"));
        assertArrayEquals(new float[]{1, 0, 0, 1}, targets.toFloatArray());
    }

    @Test void recursiveWorkflowReportsItsSource(@TempDir Path temp) throws Exception {
        var path = temp.resolve("recursive.workflow.json");
        var workflow = new Workflow();
        var call = workflow.add(WorkflowCatalog.SUBWORKFLOW, 0, 0);
        workflow.update(call.withFile(path.getFileName().toString()));
        var out = workflow.add(WorkflowCatalog.WORKFLOW_OUTPUT, 200, 0);
        workflow.connect(call.id(), "value", out.id(), 0);
        Workflow.write(path, workflow.snapshot());
        var result = WorkflowRun.evaluate(workflow.snapshot(), temp, Map.of());
        assertTrue(result.get(call.id()).error().contains("Recursive subworkflow"));
    }

    @Test void audioClassificationReusesTheSamePreparationForDatasetAndWav() throws Exception {
        var base = EXAMPLES.resolve("audio-classification");
        var graph = Workflow.read(base.resolve("Audio Classification.workflow.json"));
        assertEquals(graph.block("prepareTraining").file(), graph.block("prepareInference").file());
        var results = WorkflowRun.evaluate(graph.snapshot(), base, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));

        var prepared = (WorkflowValue.DatasetValue) results.get("prepareTraining").value();
        for (var types : List.of(new WorkflowDTypes(graph, Map.of(), base), new WorkflowDTypes(graph, results, base))) {
            assertEquals("?", types.outputName("prepareTraining", "value"));
            assertEquals("FLOAT32", types.outputName("prepareInference", "value"));
        }
        assertEquals(List.of("High tone", "Low tone"), prepared.labels());
        assertEquals(32, prepared.dataset().size());
        assertEquals(DataType.FLOAT32, prepared.dataset().get(0).features().descriptor().dataType());
        var evaluation = (Figure.ValuesTable) results.get("evaluate").figures().getFirst();
        assertEquals(List.of(List.of("Samples", "8"), List.of("Accuracy", "1.00000")), evaluation.rows());
        var high = (Figure.ValuesTable) results.get("prediction").figures().getFirst();
        assertEquals("High tone", high.rows().getFirst().get(1));

        var unchanged = new java.util.LinkedHashMap<>(results);
        for (var id : List.of("audio", "prepareInference", "singleBatch", "infer", "prediction")) unchanged.remove(id);
        graph.update(graph.block("audio").withFile("try-low.wav"));
        var lowResults = WorkflowRun.evaluate(graph.snapshot(), base, unchanged);
        lowResults.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));
        var low = (Figure.ValuesTable) lowResults.get("prediction").figures().getFirst();
        assertEquals("Low tone", low.rows().getFirst().get(1));

        graph.update(graph.block("audio").withFile("clips/High tone/01.wav"));
        var sameClip = WorkflowRun.evaluate(graph.snapshot(), base, unchanged).get("prepareInference");
        assertNull(sameClip.error());
        assertArrayEquals(prepared.dataset().get(0).features().toFloatArray(),
                WorkflowModels.tensor(sameClip.value()).toFloatArray());
    }

    @Test void sixteenMelFeaturesReportTheMismatchedInputAndRunWithAResizedModel(@TempDir Path temp) throws Exception {
        var base = EXAMPLES.resolve("audio-classification");
        var graph = Workflow.read(base.resolve("Audio Classification.workflow.json"));
        graph.restore(graph.snapshot().absoluteFiles(base));
        var preparation = Workflow.read(base.resolve("prepare-audio.workflow.json"));
        var mel = preparation.block("mel");
        var parameters = new java.util.LinkedHashMap<>(mel.parameters());
        parameters.put("bands", "16");
        preparation.update(mel.withParameters(parameters));
        var sixteen = temp.resolve("prepare-audio-16.workflow.json");
        Workflow.write(sixteen, preparation.snapshot());
        for (var id : List.of("prepareTraining", "prepareInference"))
            graph.update(graph.block(id).withFile(sixteen.toString()));

        graph.connect("model", "model", "infer", 0);
        var mismatch = WorkflowRun.evaluate(graph.snapshot(), temp, Map.of());
        assertDescriptorMismatch(mismatch.get("train"), 1,
                new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(12))),
                new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 16)));
        assertDescriptorMismatch(mismatch.get("infer"), 1,
                new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(12))),
                new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 16)));

        var original = base.resolve("tone-classifier.synmodel");
        var model = Artifacts.load(original);
        var sources = new ModelInputSources(graph.snapshot(), mismatch).find("model", model.program().inputNames());
        assertEquals(Map.of(0, new ModelEditor.InputFeatures("prepare-audio-16 → Features", Shape.of(4, 16))), sources);
        var modelFile = temp.resolve("tone-classifier-16.synmodel");
        var authored = ModelRevision.open(model);
        assertTrue(authored.authoredSource().isPresent());
        var inputShape = authored.definition().layer().inputs().getFirst().shape();
        var resized = Shape.ofDimensions(inputShape.dimension(0), new StaticDimension(16));
        Artifacts.save(modelFile, authored.withInputShapes(List.of(resized)).build(true).artifact());
        graph.update(graph.block("model").withFile(modelFile.toString()));
        graph.connect("train", "model", "infer", 0);
        var cached = new java.util.LinkedHashMap<>(mismatch);
        for (var id : List.of("model", "train", "evaluate", "infer", "prediction")) cached.remove(id);
        var result = WorkflowRun.evaluate(graph.snapshot(), temp, cached);
        result.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));
        assertEquals(Shape.of(1, 16), WorkflowModels.tensor(result.get("singleBatch").value()).descriptor().shape());
        var report = (Figure.ValuesTable) result.get("prediction").figures().getFirst();
        assertEquals("High tone", report.rows().getFirst().get(1));
    }

    @Test void trainBindsTheDeclaredBatchShapeAndKeepsThatContractOnSaveAndResume(@TempDir Path temp) throws Exception {
        var base = EXAMPLES.resolve("audio-classification");
        var graph = Workflow.read(base.resolve("Audio Classification - Bind in Train.workflow.json"));
        var example = graph.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        graph.connect(example.id(), "tensor", "model", 0);
        var oldWidth = WorkflowData.tensor(HostValue.floats(Shape.of(1, 12), new float[12]), "Example shape");
        var result = WorkflowRun.evaluate(graph.snapshot(), base, Map.of(example.id(), oldWidth));
        result.forEach((id, node) -> assertNull(node.error(), () -> id + ": " + node.error()));
        var template = assertInstanceOf(WorkflowModels.Template.class, result.get("model").value());
        assertEquals("features", template.input().shape().dimension(1).dynamicSymbol().orElseThrow());
        var trained = WorkflowModels.model(result.get("train").value()).model();
        assertEquals("features=16", ModelFile.inputBinding(trained));
        var declared = ((ValueType.Tensor) trained.program().inputTypes().getFirst()).descriptor();
        var input = declared.shape();
        assertEquals("batch", input.dimension(0).dynamicSymbol().orElseThrow());
        assertEquals(16, input.dimension(1).staticSize().orElseThrow());
        var report = (Figure.ValuesTable) result.get("prediction").figures().getFirst();
        assertEquals("High tone", report.rows().getFirst().get(1));

        var modelFile = temp.resolve("trained.synmodel");
        var exports = result.get("train").figures().stream().filter(Figure.FileOutput.class::isInstance)
                .map(Figure.FileOutput.class::cast).toList();
        exports.stream().filter(file -> file.fileName().equals("model.synmodel")).findFirst().orElseThrow().writer().write(modelFile);
        var savedModel = Artifacts.load(modelFile);
        assertEquals("features=16", ModelFile.inputBinding(savedModel));
        assertTrue(RunFiles.decode(savedModel).isEmpty());
        var runFile = temp.resolve("training.synmodel");
        exports.stream().filter(file -> file.fileName().equals("training.synmodel")).findFirst().orElseThrow().writer().write(runFile);
        assertEquals("features=16", ModelFile.inputBinding(RunFiles.load(runFile).model()));

        var train = graph.block("train");
        var options = new java.util.LinkedHashMap<>(train.parameters());
        options.put(WorkflowModels.BOUND_INPUT, "features=16");
        graph.update(train.withParameters(options));
        var savedWorkflow = temp.resolve("locked.workflow.json");
        Workflow.write(savedWorkflow, graph.snapshot());
        graph = Workflow.read(savedWorkflow);
        assertEquals("features=16", graph.block("train").parameters().get(WorkflowModels.BOUND_INPUT));

        var split = result.get("split");
        var data = (WorkflowValue.DatasetValue) split.output("train");
        var smaller = data.dataset().map("narrow-test-features", (row, context) ->
                new WorkflowValue.Sample(HostValue.floats(Shape.of(12), java.util.Arrays.copyOf(row.features().toFloatArray(), 12)),
                        row.target()));
        var splitOutputs = new java.util.LinkedHashMap<>(split.outlets());
        splitOutputs.put("train", new WorkflowValue.DatasetValue(smaller, data.batchSize(), data.padding(), data.labels()));
        var cached = new java.util.LinkedHashMap<>(result);
        cached.put("split", new WorkflowRun.Node(split.value(), null, List.of(), null, splitOutputs));
        cached.remove("train");
        var normalMismatch = WorkflowRun.evaluate(graph.snapshot(), base, cached).get("train");
        assertEquals(1, normalMismatch.failedInput());
        assertEquals("Expected FLOAT32 [batch, 16], got FLOAT32 [4, 12].", normalMismatch.error());
        var lastRun = Map.of("train", new WorkflowRun.TrainResult(result.get("train"), "epochs"));
        var resumeMismatch = WorkflowRun.evaluate(graph.snapshot(), base, cached, message -> {}, lastRun).get("train");
        assertDescriptorMismatch(resumeMismatch, 1, declared, new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 12)));

        var standalone = new Workflow();
        var model = standalone.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        standalone.update(model.withFile(modelFile.toString()));
        var tensor = standalone.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var inference = standalone.add(WorkflowCatalog.INFERENCE, 0, 0);
        standalone.connect(model.id(), "model", inference.id(), 0);
        standalone.connect(tensor.id(), "tensor", inference.id(), 1);
        var wrong = WorkflowData.tensor(HostValue.floats(Shape.of(1, 12), new float[12]), "Wrong shape");
        var reloadMismatch = WorkflowRun.evaluate(standalone.snapshot(), temp, Map.of(tensor.id(), wrong)).get(inference.id());
        assertDescriptorMismatch(reloadMismatch, 1, declared, new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 12)));
    }

    @Test void portableGustyTrainsAndPredictsFromItsOwnDirectory(@TempDir Path directory) throws Exception {
        var assets = EXAMPLES.resolve("gusty");
        for (var name : List.of("Gusty.workflow.json", "forecast.synmodel", "synthetic-weather.synbatches"))
            Files.copy(assets.resolve(name), directory.resolve(name));
        var graph = Workflow.read(directory.resolve("Gusty.workflow.json"));
        var result = WorkflowRun.evaluate(graph.snapshot(), directory, Map.of());
        result.forEach((id, node) -> assertNull(node.error(), id));
        var checkpoint = ((WorkflowValue.Checkpoint) result.get("train").output("checkpoint")).run();
        assertEquals(6, checkpoint.metrics().lossHistory().size());
        for (var point : checkpoint.metrics().lossHistory()) {
            assertTrue(Double.isFinite(point.training().orElseThrow()));
            assertTrue(Double.isFinite(point.validation().orElseThrow()));
        }
        var forecast = (Figure.ValuesTable) result.get("forecast").figures().getFirst();
        assertEquals(12, forecast.rows().size());
        for (var row : forecast.rows()) assertTrue(Double.isFinite(Double.parseDouble(row.getLast())));
    }

    private static Map<String, WorkflowRun.Node> example(String name) throws Exception {
        var graph = Workflow.read(EXAMPLES.resolve(name + ".workflow.json"));
        var result = WorkflowRun.evaluate(graph.snapshot(), EXAMPLES, Map.of());
        var errors = result.entrySet().stream().filter(entry -> entry.getValue().error() != null)
                .map(entry -> entry.getKey() + ": " + entry.getValue().error()).toList();
        assertTrue(errors.isEmpty(), errors::toString);
        return result;
    }

    private static void write(Path path, WorkflowRun.Node result) throws Exception {
        for (var figure : result.figures()) {
            if (figure instanceof Figure.FileOutput file) {
                file.writer().write(path);
                return;
            }
        }
        fail("No export was produced for " + path);
    }
}
