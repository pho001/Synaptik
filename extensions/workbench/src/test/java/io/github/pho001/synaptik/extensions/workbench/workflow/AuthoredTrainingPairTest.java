package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.extensions.workbench.model.ModelEditor;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.awt.Component;
import java.awt.Container;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredTrainingPairTest {
    @Test void bothFilesOpenForAuthoredEditingButOnlyTheCheckpointStartsInResumeMode(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 1).seed(42).named("head").linear(1).build();
        var initial = ModelPreparation.training(model, model.initialState(),
                new ModelPreparation.Objective(0, model.outputDescriptor(),
                        (p, y) -> p.meanSquaredError(y, LossReduction.MEAN),
                        Map.of("mse", (p, y) -> MetricValue.mean(p.meanSquaredError(y, LossReduction.NONE)))),
                Optional.empty(), new Sgd(.05, .5, 0), false, Optional.empty());
        var shape = Shape.of(2, 1);
        var targets = HostValue.floats(shape, 2, 3);
        var nextInput = HostValue.floats(shape, 4, 5);
        var dataPath = temp.resolve("data.synbatches");
        BatchFiles.save(dataPath, List.of(new TrainingBatch(List.of(HostValue.floats(shape, 1, 2), targets), 2),
                new TrainingBatch(List.of(nextInput, targets), 2)));
        var modelPath = temp.resolve("model.synmodel");
        var checkpointPath = temp.resolve("checkpoint.synmodel");

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla")); var data = BatchFiles.open(dataPath)) {
            class StopAfterFirstBatch implements BatchSource {
                TrainingRunner runner;
                @Override public List<List<TensorDescriptor>> inputSignatures() { return data.inputSignatures(); }
                @Override public long batchesPerEpoch() { return data.batchesPerEpoch(); }
                @Override public long examplesPerEpoch() { return data.examplesPerEpoch(); }
                @Override public TrainingBatch peek() throws IOException { return data.peek(); }
                @Override public void advance() { data.advance(); runner.requestStop(); }
                @Override public void nextEpoch() { data.nextEpoch(); }
                @Override public BatchSourceState snapshot() { return data.snapshot(); }
                @Override public void close() {}
            }
            var stop = new StopAfterFirstBatch();
            try (var runner = TrainingRunner.create(Execution.on(runtime), initial, stop, null, RunOptions.epochs(1))) {
                stop.runner = runner;
                runner.run();
                assertEquals(RunPhase.STOPPED, runner.snapshot().phase());
                var boundary = runner.checkpoint();
                RunFiles.save(checkpointPath, boundary);
                Artifacts.save(modelPath, runner.modelArtifact());
                var opened = RunFiles.load(checkpointPath);
                assertEquals(boundary.progress(), opened.progress());
                assertEquals(boundary.metrics(), opened.metrics());
                assertEquals(1, opened.progress().completedBatches());
                assertEquals(2, opened.progress().completedExamples());
                assertEquals(1, opened.metrics().training().observedBatches());
                try (var restored = BatchFiles.open(dataPath);
                     var resumed = TrainingRunner.resume(Execution.on(runtime), opened, restored, null)) {
                    assertEquals(boundary.source(), restored.snapshot());
                    assertEquals(-1L, nextInput.data().mismatch(restored.peek().inputs().getFirst().data()));
                }
            }
        }

        var checkpoint = ModelEditor.readSource(checkpointPath, false);
        var frozen = ModelEditor.readSource(modelPath, false);
        var source = model.source().orElseThrow();
        assertTrue(RunFiles.decode(frozen.artifact()).isEmpty());
        assertEquals(source, checkpoint.artifact().program().source().orElseThrow());
        assertEquals(source, frozen.artifact().program().source().orElseThrow());
        assertEquals(checkpoint.artifact().state().schema(), frozen.artifact().state().schema());
        for (var entry : checkpoint.artifact().state().schema().entries()) {
            String name = entry.name();
            assertEquals(-1L, checkpoint.artifact().state().data(name).mismatch(frozen.artifact().state().data(name)), name);
        }
        for (String name : List.of("head/weight", "optimizer/sgd/momentum/head/weight")) {
            assertNotEquals(-1L, initial.state().data(name).mismatch(frozen.artifact().state().data(name)), name);
        }

        for (var path : List.of(modelPath, checkpointPath)) {
            var opened = path.equals(modelPath) ? frozen : checkpoint;
            var edited = temp.resolve("edited-" + path.getFileName());
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(path, opened, () -> {}, Map.of());
                try {
                    assertTrue(editor.editable());
                    control(editor.view(), JButton.class, "head").doClick(0);
                    control(editor.view(), JTextField.class, "Use name").setText("classifier");
                    control(editor.view(), JButton.class, "Rename use").doClick(0);
                    assertDoesNotThrow(() -> editor.save(edited));
                } finally { editor.close(); }
            });
            var artifact = Artifacts.load(edited);
            var revised = artifact.program().source().orElseThrow();
            var use = revised.structure().children().getFirst();
            assertEquals("classifier", use.layer().name());
            assertEquals(source.structure().children().getFirst().useId(), use.useId());
            assertEquals(source.stateSlots(), revised.stateSlots());
            assertEquals(path.equals(checkpointPath), RunFiles.decode(artifact).isPresent());
        }

        var graph = new Workflow();
        var frozenSource = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 0);
        var resumeSource = graph.add(WorkflowCatalog.LOAD_MODEL, 0, 100);
        graph.update(frozenSource.withFile(modelPath.toString()));
        graph.update(resumeSource.withFile(checkpointPath.toString()));
        var freshTrain = graph.add(WorkflowCatalog.TRAIN, 200, 0);
        var resumeTrain = graph.add(WorkflowCatalog.TRAIN, 200, 100);
        var builder = graph.add(WorkflowCatalog.MODEL_BUILDER, 0, 200);
        var unresolvedTrain = graph.add(WorkflowCatalog.TRAIN, 200, 200);
        graph.connect(frozenSource.id(), "model", freshTrain.id(), 0);
        graph.connect(resumeSource.id(), "model", resumeTrain.id(), 0);
        graph.connect(builder.id(), "model", unresolvedTrain.id(), 0);
        try (var worker = Executors.newSingleThreadExecutor()) {
            var editor = new WorkflowEditor[1];
            try {
                SwingUtilities.invokeAndWait(() -> {
                    editor[0] = new WorkflowEditor(graph, temp.resolve("workflow.json"), worker, () -> {});
                    editor[0].select(freshTrain.id());
                    editor[0].select(resumeTrain.id());
                });
                worker.submit(() -> {}).get(10, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    editor[0].select(freshTrain.id());
                    assertTrue(hasLabel(editor[0].view(), "New run from saved model"));
                    assertFalse(hasLabel(editor[0].view(), "Resume saved run"));
                    var freshModes = List.of(WorkflowLearning.FROM_SOURCE, WorkflowLearning.NEW_RUN);
                    assertEquals(freshModes, runModes(editor[0].view()));
                    var allModes = List.of(WorkflowLearning.FROM_SOURCE, WorkflowLearning.NEW_RUN, WorkflowLearning.RESUME_RUN);
                    editor[0].select(resumeTrain.id());
                    assertTrue(hasLabel(editor[0].view(), "Resume saved run"));
                    assertTrue(hasLabel(editor[0].view(), "Completed epochs in saved run · 0"));
                    assertEquals(allModes, runModes(editor[0].view()));
                    editor[0].select(unresolvedTrain.id());
                    assertEquals(allModes, runModes(editor[0].view()));

                    graph.update(freshTrain.withParameters(Map.of(WorkflowLearning.RUN_MODE, WorkflowLearning.RESUME_RUN)));
                    editor[0].select(freshTrain.id());
                    assertTrue(hasLabel(editor[0].view(), "Resume requires a model saved with run continuation."));
                    assertEquals(freshModes, runModes(editor[0].view()));
                    assertEquals(WorkflowLearning.RESUME_RUN, graph.block(freshTrain.id()).parameters().get(WorkflowLearning.RUN_MODE));
                    control(editor[0].view(), JButton.class, "Apply parameters").doClick(0);
                    assertEquals(WorkflowLearning.FROM_SOURCE, graph.block(freshTrain.id()).parameters().get(WorkflowLearning.RUN_MODE));
                });
            } finally {
                if (editor[0] != null) SwingUtilities.invokeAndWait(editor[0]::close);
            }
        }
    }

    private static List<String> runModes(Component root) {
        var modes = control(root, JComboBox.class, "Run mode");
        return java.util.stream.IntStream.range(0, modes.getItemCount())
                .mapToObj(index -> ((WorkflowCatalog.Choice) modes.getItemAt(index)).id()).toList();
    }

    private static boolean hasLabel(Component root, String text) {
        return components(root).filter(JLabel.class::isInstance).map(JLabel.class::cast)
                .anyMatch(label -> text.equals(label.getText()));
    }

    private static <T extends Component> T control(Component root, Class<T> type, String name) {
        return components(root).filter(type::isInstance).map(type::cast)
                .filter(component -> component.getAccessibleContext() != null
                        && name.equals(component.getAccessibleContext().getAccessibleName()))
                .findFirst().orElseThrow(() -> new AssertionError("Missing control: " + name));
    }

    private static Stream<Component> components(Component component) {
        return Stream.concat(Stream.of(component), component instanceof Container parent
                ? Arrays.stream(parent.getComponents()).flatMap(AuthoredTrainingPairTest::components) : Stream.empty());
    }
}
