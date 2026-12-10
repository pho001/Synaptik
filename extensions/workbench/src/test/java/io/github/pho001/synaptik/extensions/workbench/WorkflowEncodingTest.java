package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.extensions.workbench.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.DatasetValue;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.TensorValue;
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
                context(temp, graph), new Node[]{node(template), node(training), node(validation)}));
        assertTrue(failure.getMessage().contains("class labels"));
    }

    @Test void persistsWordMeaningsThroughTrainingResumeAndPrediction(@TempDir Path temp) throws Exception {
        Files.writeString(temp.resolve("train.txt"), "cat\tred blue\ndog\tblue red\n");
        Files.writeString(temp.resolve("valid.txt"), "cat\tblue red\ndog\tnew red\n");
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.DATASET_INPUT, 0, 0,
                Map.of("mode", "Text", "textLabel", "Label + tab + text", "classes", "2"));
        var context = context(temp, graph);
        var training = (DatasetValue) WorkflowData.dataset(input.withFile("train.txt"), context, new Node[]{null}).value();
        var validation = (DatasetValue) WorkflowData.dataset(input.withFile("valid.txt"), context, new Node[]{null}).value();
        training = new DatasetValue(training.dataset(), 2, 0, training.labels(), training.words());
        validation = new DatasetValue(validation.dataset(), 2, 0, validation.labels(), validation.words());
        var encoding = WorkflowEncoding.of(training);
        var aligned = (DatasetValue) encoding.align(validation);
        assertArrayEquals(new float[]{2, 1}, aligned.dataset().get(0).features().toFloatArray());
        assertArrayEquals(new float[]{0, 1}, aligned.dataset().get(1).features().toFloatArray());
        assertArrayEquals(new float[]{1, 2}, validation.dataset().get(0).features().toFloatArray());

        var train = graph.add(WorkflowCatalog.TRAIN, 0, 0, Map.of("epochs", "1", "loss", "Cross entropy"));
        var builder = graph.add(WorkflowCatalog.MODEL_BUILDER, 0, 0, Map.of("shape", "0 2", "layers", "Dense 2"));
        try (var runtime = Runtimes.open()) {
            context = new WorkflowRun.Context(Execution.on(runtime), temp, graph.snapshot(), new HashMap<>(),
                    Set.of(), new HashMap<>(), message -> {}, Map.of(), WorkflowRun.Observer.NONE);
            var model = WorkflowModels.build(builder, context, new Node[]{null});
            var trained = WorkflowLearning.train(train, context, new Node[]{model, node(training), node(validation)});
            var artifact = WorkflowModels.model(trained).model();
            assertEquals(encoding, WorkflowEncoding.saved(artifact));
            Artifacts.save(temp.resolve("model.synmodel"), artifact);
            var loaded = Artifacts.load(temp.resolve("model.synmodel"));
            assertEquals(encoding, WorkflowEncoding.saved(loaded));

            var checkpoint = new WorkflowRun.TrainResult(trained, "epochs").checkpoint();
            RunCheckpoints.save(temp.resolve("run.synrun"), checkpoint);
            var resume = train.withFile("run.synrun").withParameters(Map.of("epoch", "2"));
            var continued = WorkflowLearning.train(resume, context, new Node[]{null, node(training), node(validation)});
            assertEquals(2, WorkflowLearning.completedEpochs(new WorkflowRun.TrainResult(continued, "epoch").checkpoint()));
            assertEquals(encoding, WorkflowEncoding.saved(WorkflowModels.model(continued).model()));

            var batch = graph.add(WorkflowCatalog.DATASET_BATCH, 0, 0, Map.of("size", "2"));
            var features = WorkflowData.batch(batch, context, new Node[]{node(validation)}).atOutput("features");
            assertEquals(validation.words(), ((TensorValue) features.value()).words());
            var infer = graph.add(WorkflowCatalog.INFERENCE, 0, 0);
            var predicted = WorkflowModels.infer(infer, context,
                    new Node[]{node(new WorkflowValue.Model(loaded)), features, null, null});
            assertArrayEquals(new float[]{2, 1, 0, 1}, WorkflowModels.tensor(predicted.atOutput("usedInputs")).toFloatArray());

            var evaluate = graph.add(WorkflowCatalog.EVALUATE, 0, 0, Map.of("metric", "Classification"));
            var wrongLabels = new DatasetValue(validation.dataset(), 2, 0, List.of("cat", "horse"), validation.words());
            var evaluationContext = context;
            assertThrows(IllegalArgumentException.class, () -> WorkflowLearning.evaluate(evaluate, evaluationContext,
                    new Node[]{node(new WorkflowValue.Model(loaded)), node(wrongLabels)}));
        }
    }

    private static DatasetValue csv(List<List<String>> rows) throws Exception {
        var block = new Workflow.Block("csv", WorkflowCatalog.DATASET_INPUT, 0, 0, "",
                Map.of("mode", "CSV", "target", "label", "classes", "2"));
        return (DatasetValue) WorkflowData.dataset(block, null,
                new Node[]{node(new WorkflowValue.Table(List.of("x", "label"), rows))}).value();
    }

    private static Node node(WorkflowValue value) { return new Node(value, null, List.of(), null); }
    private static WorkflowRun.Context context(Path base, Workflow graph) {
        return new WorkflowRun.Context(null, base, graph.snapshot(), new HashMap<>(), Set.of(), new HashMap<>(),
                message -> {}, Map.of(), WorkflowRun.Observer.NONE);
    }
}
