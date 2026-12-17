package io.github.pho001.synaptik.extensions.studio;

import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class RunControllerTest {
    @Test void exportReceiptsStayDetachedAndDistinguishPendingSuccessAndFailure() {
        var run = new FakeRunSession();
        var controller = new RunController(run);
        controller.save('w', Path.of("run.synmodel"));
        controller.save('m', Path.of("model.synmodel"));
        var pending = controller.view();
        assertTrue(pending.exports().stream().allMatch(item -> item.status() == RunExport.Status.PENDING));
        run.saves.getFirst().result().completeExceptionally(new IllegalStateException("disk full"));
        run.saves.getLast().result().complete(Path.of("model.synmodel"));
        controller.refresh();
        assertTrue(controller.view().notice().startsWith("Save failed"));
        assertEquals(List.of(RunExport.Status.FAILED, RunExport.Status.SAVED),
                controller.view().exports().stream().map(RunExport::status).toList());
        assertTrue(pending.exports().stream().allMatch(item -> item.status() == RunExport.Status.PENDING));
        assertThrows(UnsupportedOperationException.class, () -> pending.exports().clear());
        for (int i = 0; i < 100; i++) {
            controller.save('w', Path.of("run" + i + ".synmodel"));
            run.saves.getLast().result().complete(Path.of("run" + i + ".synmodel"));
            controller.refresh();
        }
        assertEquals(64, controller.view().exports().size());
        assertEquals(Path.of("run99.synmodel"), controller.view().exports().getLast().destination());
    }

    @Test void predictionRejectsTrainingControlsAndExportsWithoutSendingThemToTheOwner() {
        var run = new FakeRunSession();
        run.ready = true;
        var controller = new RunController(run, false);
        controller.confirmStart(); controller.pause(); controller.resume();
        assertFalse(controller.save('w', Path.of("run.synmodel")));
        assertTrue(run.commands.isEmpty());
        controller.stop();
        assertEquals(List.of("stop"), run.commands);
    }

    @Test void leavingWaitsForAllConfirmedExportsAndProtectsOtherPendingKinds() {
        var run = new FakeRunSession();
        var controller = new RunController(run);
        Path checkpoint = Path.of("run.synmodel"), model = Path.of("model.synmodel");
        assertTrue(controller.save('w', checkpoint));
        assertTrue(controller.save('m', model));
        assertEquals(List.of(checkpoint), run.saves.get(1).guards());
        controller.leaveAfterSaves();
        controller.refresh();
        assertFalse(run.commands.contains("stop"));

        run.saves.getFirst().result().complete(checkpoint);
        controller.refresh();
        assertEquals(1, controller.view().pendingExports());
        assertFalse(run.commands.contains("stop"));
        run.saves.getLast().result().complete(model);
        controller.refresh();
        assertEquals(List.of("save w", "save m", "stop"), run.commands);
        assertFalse(controller.finished(), "the owner still has to close its resources");
        run.done = true;
        assertTrue(controller.finished());
        controller.refresh();
        assertEquals(1, run.commands.stream().filter("stop"::equals).count());
    }

    @Test void failedExportCancelsLeavingAndDoesNotStopWhenRemainingExportsComplete() {
        var run = new FakeRunSession();
        var controller = new RunController(run);
        controller.save('w', Path.of("run.synmodel"));
        controller.save('m', Path.of("model.synmodel"));
        controller.leaveAfterSaves();
        run.saves.getFirst().result().completeExceptionally(new IllegalStateException("disk full"));
        controller.refresh();
        assertFalse(controller.leaving());
        assertFalse(controller.stoppingAfterSaves());
        assertTrue(controller.view().notice().contains("disk full"));
        run.saves.getLast().result().complete(Path.of("model.synmodel"));
        controller.refresh();
        assertFalse(run.commands.contains("stop"));
        assertEquals(0, controller.view().pendingExports());
    }

    @Test void interruptionKeepsExit130EvenWhenAnExportFailsDuringCleanup() {
        var run = new FakeRunSession();
        var controller = new RunController(run);
        controller.save('w', Path.of("run.synmodel"));
        controller.interrupt();
        run.saves.getFirst().result().completeExceptionally(new IllegalStateException("owner closing"));
        controller.refresh();
        assertTrue(controller.leaving());
        assertFalse(controller.finished());
        run.done = true;
        assertTrue(controller.finished());
        assertEquals(130, controller.exitCode());
        assertEquals(List.of("save w", "stop"), run.commands);
    }

    @Test void preflightDoesNotAdmitExportsOrConfirmStartThroughRendering() {
        var run = new FakeRunSession();
        run.ready = true;
        run.snapshot = null;
        var controller = new RunController(run);
        var workspace = new RunWorkspace(CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "1"));
        for (int i = 0; i < 3; i++) {
            workspace.update(controller.view());
            workspace.frame(80, 24, true, "");
        }
        assertTrue(run.commands.isEmpty());
        assertFalse(controller.save('w', Path.of("run.synmodel")));
        assertTrue(run.saves.isEmpty());
        controller.confirmStart();
        assertEquals(List.of("confirm"), run.commands);
    }

    @Test void detachedViewSurvivesLaterOwnerUpdatesWithoutSendingCommands() {
        var run = new FakeRunSession();
        var controller = new RunController(run);
        var view = controller.view();
        run.details.clear();
        run.done = true;
        assertEquals(List.of("Detached run summary"), view.details());
        assertFalse(view.done());
        assertThrows(UnsupportedOperationException.class, () -> view.details().clear());
        assertTrue(run.commands.isEmpty());
    }

    @Test void closedOwnerRejectsControlAndExportRequests() {
        var run = new FakeRunSession();
        run.done = true;
        run.code = 2;
        var controller = new RunController(run);
        controller.confirmStart();
        controller.pause();
        controller.resume();
        controller.stop();
        assertFalse(controller.save('w', Path.of("run.synmodel")));
        assertTrue(run.commands.isEmpty());
        assertEquals(2, controller.exitCode());
    }
}
