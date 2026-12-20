package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.DatasetValue;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TensorValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class WorkflowEncodingTest {
    @Test void rejectsDifferentClassMeaningsBeforeTraining(@TempDir Path temp) throws Exception {
        var training = csv(List.of(List.of("1", "cat"), List.of("2", "dog")));
        var validation = csv(List.of(List.of("2", "dog")));
        assertArrayEquals(new float[]{0, 1}, training.dataset().get(1).target().toFloatArray());
        assertArrayEquals(new float[]{1, 0}, validation.dataset().get(0).target().toFloatArray());
        var graph = new Workflow();
        var train = graph.add(WorkflowCatalog.TRAIN, 0, 0);
        var template = new WorkflowModels.Template(null, List.of(), 0);
        var failure = assertThrows(IllegalArgumentException.class, () -> WorkflowLearning.train(train,
                context(temp, graph), new WorkflowRun.Inputs(node(template), node(training), node(validation))));
        assertTrue(failure.getMessage().contains("class labels"));
    }

    @Test void persistsWordMeaningsThroughTrainingResumeAndPrediction(@TempDir Path temp) throws Exception {
        Files.writeString(temp.resolve("train.txt"), "cat\tred blue\ndog\tblue red\n");
        Files.writeString(temp.resolve("valid.txt"), "cat\tblue red\ndog\tnew red\n");
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.DATASET_INPUT, 0, 0,
                Map.of("mode", "Text", "textLabel", "Label + tab + text", "classes", "2"));
        var context = context(temp, graph);
        var training = (DatasetValue) WorkflowData.dataset(input.withFile("train.txt"), context, new WorkflowRun.Inputs(1)).value();
        var validation = (DatasetValue) WorkflowData.dataset(input.withFile("valid.txt"), context, new WorkflowRun.Inputs(1)).value();
        training = new DatasetValue(training.dataset(), 2, 0, training.labels(), training.words());
        validation = new DatasetValue(validation.dataset(), 2, 0, validation.labels(), validation.words());
        var encoding = WorkflowEncoding.of(training);
        var aligned = (DatasetValue) encoding.align(validation);
        assertArrayEquals(new float[]{2, 1}, aligned.dataset().get(0).features().toFloatArray());
        assertArrayEquals(new float[]{0, 1}, aligned.dataset().get(1).features().toFloatArray());
        assertArrayEquals(new float[]{1, 2}, validation.dataset().get(0).features().toFloatArray());

        var train = graph.add(WorkflowCatalog.TRAIN, 0, 0, Map.of("epochs", "1", "loss", "Cross entropy"));
        var builder = graph.add(WorkflowCatalog.MODEL_BUILDER, 0, 0, Map.of("shape", "0 2", "layers", "Dense 2"));
        var configuration = RuntimeConfiguration.defaults();
        try (var runtime = Runtimes.open(configuration)) {
            var execution = Execution.on(runtime);
            context = new WorkflowRun.Context(configuration, () -> execution, temp, graph.snapshot(), new HashMap<>(),
                    Set.of(), new HashMap<>(), message -> {}, Map.of(), WorkflowRun.Observer.NONE);
            var model = WorkflowModels.build(builder, context, new WorkflowRun.Inputs(1));
            var trained = WorkflowLearning.train(train, context, new WorkflowRun.Inputs(model, node(training), node(validation)));
            var checkpoint = new WorkflowRun.TrainResult(trained, "epochs").checkpoint();
            var publicEncoding = Map.of("workbench.datasetEncoding", "{\"labels\":[\"dog\",\"cat\"],\"words\":[\"blue\",\"red\"]}");
            var metadata = new ModelMetadata("", "", "", "", 0, "", publicEncoding, "", Map.of(),
                    checkpoint.model().program().metadata().orElseThrow().applicationProperties());
            checkpoint = checkpoint.withModelMetadata(metadata);
            var artifact = checkpoint.model();
            assertEquals(encoding, WorkflowEncoding.saved(artifact));
            Artifacts.save(temp.resolve("model.synmodel"), artifact);
            var loaded = Artifacts.load(temp.resolve("model.synmodel"));
            assertEquals(encoding, WorkflowEncoding.saved(loaded));
            assertTrue(RunFiles.decode(loaded).isEmpty());
            assertThrows(java.io.IOException.class, () -> RunFiles.load(temp.resolve("model.synmodel")));

            RunFiles.save(temp.resolve("run.synmodel"), checkpoint);
            var resume = train.withFile("run.synmodel").withParameters(Map.of("epoch", "2"));
            var continued = WorkflowLearning.train(resume, context, new WorkflowRun.Inputs(null, node(training), node(validation)));
            assertEquals(2, WorkflowLearning.completedEpochs(new WorkflowRun.TrainResult(continued, "epoch").checkpoint()));
            var resumed = WorkflowModels.model(continued.value()).model();
            assertEquals(encoding, WorkflowEncoding.saved(resumed));
            assertEquals(publicEncoding, resumed.program().metadata().orElseThrow().properties());

            var batch = graph.add(WorkflowCatalog.DATASET_BATCH, 0, 0, Map.of("size", "2"));
            var features = WorkflowData.batch(batch, context, new WorkflowRun.Inputs(node(validation))).atOutput("features");
            assertEquals(validation.words(), ((TensorValue) features.value()).words());
            var infer = graph.add(WorkflowCatalog.INFERENCE, 0, 0);
            var predicted = WorkflowModels.infer(infer, context,
                    new WorkflowRun.Inputs(node(new WorkflowValue.Model(resumed)), features, null, null));
            assertArrayEquals(new float[]{2, 1, 0, 1}, WorkflowModels.tensor(predicted.output("usedInputs")).toFloatArray());
            var figures = predicted.atOutput("prediction").figures();
            assertEquals(1, figures.size());
            assertEquals(loaded.program().outputNames().getFirst(), ((ValuesTable) figures.getFirst()).title());
            assertTrue(predicted.atOutput("usedInputs").figures().isEmpty());

            var evaluate = graph.add(WorkflowCatalog.EVALUATE, 0, 0, Map.of("metric", "Classification"));
            var checks = new java.util.concurrent.atomic.AtomicInteger();
            var cancellable = new WorkflowRun.Context(configuration, context.executionSource(), temp, graph.snapshot(), new HashMap<>(),
                    Set.of(), new HashMap<>(), message -> {}, Map.of(), new WorkflowRun.Observer() {
                        @Override public void checkCancelled() {
                            if (checks.incrementAndGet() == 2) throw new java.util.concurrent.CancellationException();
                        }
                    });
            var single = new DatasetValue(validation.dataset(), 1, 0, validation.labels(), validation.words());
            assertThrows(java.util.concurrent.CancellationException.class, () -> WorkflowLearning.evaluate(evaluate,
                    cancellable, new WorkflowRun.Inputs(node(new WorkflowValue.Model(loaded)), node(single))));
            var wrongLabels = new DatasetValue(validation.dataset(), 2, 0, List.of("cat", "horse"), validation.words());
            var evaluationContext = context;
            assertThrows(IllegalArgumentException.class, () -> WorkflowLearning.evaluate(evaluate, evaluationContext,
                    new WorkflowRun.Inputs(node(new WorkflowValue.Model(loaded)), node(wrongLabels))));
        }
    }

    @Test void tensorDatasetKeepsTheLabelsOfItsTargets() throws Exception {
        var original = csv(List.of(List.of("1", "cat"), List.of("2", "dog")));
        var different = csv(List.of(List.of("1", "cat"), List.of("2", "fox")));
        var graph = new Workflow();
        var batch = graph.add(WorkflowCatalog.DATASET_BATCH, 0, 0, Map.of("size", "2"));
        var tensors = graph.add(WorkflowCatalog.TENSOR_DATASET, 0, 0);
        var features = WorkflowData.batch(batch, null, new WorkflowRun.Inputs(node(original))).atOutput("features");
        for (var source : List.of(original, different)) {
            var targets = WorkflowData.batch(batch, null, new WorkflowRun.Inputs(node(source))).atOutput("targets");
            assertEquals(1, targets.figures().size());
            assertEquals("Batch targets", ((ValuesTable) targets.figures().getFirst()).title());
            var rebuilt = (DatasetValue) WorkflowTensorData.tensors(tensors, null,
                    new WorkflowRun.Inputs(features, targets, null, null)).value();
            assertEquals(source.labels(), rebuilt.labels());
            assertArrayEquals(source.dataset().get(1).target().toFloatArray(), rebuilt.dataset().get(1).target().toFloatArray());
            if (source == original) assertSame(rebuilt, WorkflowEncoding.of(original).align(rebuilt));
            else assertThrows(IllegalArgumentException.class, () -> WorkflowEncoding.of(original).align(rebuilt));
        }
    }

    private static DatasetValue csv(List<List<String>> rows) throws Exception {
        var block = new Workflow.Block("csv", WorkflowCatalog.DATASET_INPUT, 0, 0, "",
                Map.of("mode", "CSV", "target", "label", "classes", "2"));
        return (DatasetValue) WorkflowData.dataset(block, null,
                new WorkflowRun.Inputs(node(new WorkflowValue.Table(List.of("x", "label"), rows)))).value();
    }

    private static Node node(WorkflowValue value) { return new Node(value, null, List.of(), null); }
    private static WorkflowRun.Context context(Path base, Workflow graph) {
        return new WorkflowRun.Context(RuntimeConfiguration.defaults(), null, base, graph.snapshot(), new HashMap<>(), Set.of(), new HashMap<>(),
                message -> {}, Map.of(), WorkflowRun.Observer.NONE);
    }
}
