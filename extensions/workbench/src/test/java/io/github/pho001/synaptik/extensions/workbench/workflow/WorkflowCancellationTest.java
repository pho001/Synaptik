package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class WorkflowCancellationTest {
    @Test void closingStopsTrainingEvenWhenItsStartRacesWithClose() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            for (boolean closeFirst : List.of(false, true)) {
                var graph = new Workflow();
                var train = graph.add(WorkflowCatalog.TRAIN, 0, 0);
                var stopped = new AtomicBoolean();
                var loss = new WorkflowLearning.LiveLoss(List::of, false, "Loss", 0, 10,
                        () -> fail("Closing must stop at a batch boundary, not wait for an epoch."), () -> stopped.set(true));
                var editor = new WorkflowEditor[1];
                SwingUtilities.invokeAndWait(() -> {
                    editor[0] = new WorkflowEditor(graph, null, worker, () -> {});
                    if (closeFirst) editor[0].close();
                });
                worker.submit(() -> editor[0].trainingStarted(train, loss)).get(5, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(editor[0]::close);
                assertTrue(stopped.get());
            }
        }
    }

    @Test void closingCancelsQueuedWorkWithoutBlockingAnotherTab() throws Exception {
        var release = new CountDownLatch(1);
        try (var worker = Executors.newSingleThreadExecutor()) {
            worker.submit(() -> { release.await(); return null; });
            try {
                SwingUtilities.invokeAndWait(() -> {
                    var graph = new Workflow();
                    graph.add(WorkflowCatalog.WAV, 0, 0);
                    var editor = new WorkflowEditor(graph, Path.of("closed.workflow.json"), worker, () -> {});
                    editor.run();
                    editor.close();
                    try {
                        var field = WorkflowEditor.class.getDeclaredField("pendingWork");
                        field.setAccessible(true);
                        assertTrue(((Future<?>) field.get(editor)).isCancelled());
                    } catch (ReflectiveOperationException error) { throw new AssertionError(error); }
                });
            } finally { release.countDown(); }
            assertEquals("next tab", worker.submit(() -> "next tab").get(5, TimeUnit.SECONDS));
        }
    }

    @Test void closedTabSkipsQueuedModelPreview(@TempDir Path temp) throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            var release = new CountDownLatch(1);
            worker.submit(() -> { release.await(); return null; });
            var preview = new java.util.concurrent.atomic.AtomicReference<java.util.concurrent.CompletableFuture<?>>();
            try {
                SwingUtilities.invokeAndWait(() -> {
                    var editor = new WorkflowEditor(new Workflow(), null, worker, () -> {});
                    preview.set(editor.previewModel(temp.resolve("missing.onnx"), false));
                    editor.close();
                });
            } finally { release.countDown(); }
            var error = assertThrows(java.util.concurrent.ExecutionException.class, () -> preview.get().get(5, TimeUnit.SECONDS));
            assertInstanceOf(CancellationException.class, error.getCause());
        }
    }

    @Test void cancellationLeavesDownstreamBlocksUnexecuted() {
        var graph = new Workflow();
        graph.add(WorkflowCatalog.WAV, 0, 0);
        var context = new WorkflowRun.Context(RuntimeConfiguration.defaults(), null, Path.of("."), graph.snapshot(), new HashMap<>(), Set.of(),
                new HashMap<>(), message -> {}, Map.of(), new WorkflowRun.Observer() {
                    @Override public void checkCancelled() { throw new CancellationException("closed"); }
                    @Override public void blockStarted(Workflow.Block block) { fail("A closed workflow must not start a block."); }
                });
        assertThrows(CancellationException.class, () -> WorkflowRun.evaluate(context, Map.of()));
    }

    @Test void nestedWorkflowsKeepTheParentCancellation(@TempDir Path temp) throws Exception {
        var child = new Workflow();
        child.add(WorkflowCatalog.WAV, 0, 0);
        Workflow.write(temp.resolve("child.workflow.json"), child.snapshot());
        var parent = new Workflow();
        var block = parent.add(WorkflowCatalog.SUBWORKFLOW, 0, 0).withFile("child.workflow.json");
        var context = new WorkflowRun.Context(RuntimeConfiguration.defaults(), null, temp, parent.snapshot(), new HashMap<>(), Set.of(),
                new HashMap<>(), message -> {}, Map.of(), new WorkflowRun.Observer() {
                    @Override public void checkCancelled() { throw new CancellationException("parent closed"); }
                });
        assertThrows(CancellationException.class, () -> WorkflowComposition.run(block, context, new WorkflowRun.Inputs(null, null, null)));
    }
}
