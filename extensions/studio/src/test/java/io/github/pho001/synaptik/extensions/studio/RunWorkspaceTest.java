package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.*;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.OptionalDouble;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class RunWorkspaceTest {
    @Test void loadedCheckpointHasAnExplicitStartActionSeparateFromPausedContinuation() {
        var run = new FakeRunSession(); run.ready = true; run.snapshot = null;
        var workspace = new RunWorkspace(CliOptions.parse("resume", "--run", "loaded.synmodel"));
        workspace.update(new RunController(run).view());
        assertTrue(workspace.frame(120, 18, true, "").lines().get(3).toString()
                .contains("Enter Resume from training snapshot"));
        run.ready = false; run.done = true;
        run.automaticExports = List.of(new RunExport(1, 'w', Path.of("newer.synmodel"), RunExport.Status.SAVED, "saved"));
        workspace.update(new RunController(run).view());
        assertTrue(workspace.frame(120, 18, true, "").lines().get(3).toString()
                .contains("c Resume training snapshot"));
        assertTrue(String.join("\n", workspace.content(120)).contains("Loaded checkpoint: loaded.synmodel"));
        assertEquals(Path.of("newer.synmodel"), workspace.savedSnapshot());
        assertTrue(run.commands.isEmpty());
    }

    @Test void trainingControlsStayVisibleWhenScrollingAnyTabAndFollowTheRunState() {
        var run = new FakeRunSession();
        var workspace = workspace(run, false);
        for (int i = 0; i < workspace.tabs().size(); i++) {
            workspace.handle(character((char) ('1' + i)), 4, 100);
            workspace.handle(key(TuiConsole.Kind.END), 4, 100);
            String controls = workspace.frame(100, 12, true, "").lines().get(3).toString();
            assertTrue(controls.contains("r Resume"));
            assertTrue(controls.contains("w Save snapshot"));
        }
        assertTrue(workspace.frame(100, 12, true, "").shortcuts().footer(100, false).toString().contains("[w]"));
        run.snapshot = new RunSnapshot(RunPhase.RUNNING, RunOptions.epochs(1), 0, 0, 1, 1,
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0), Optional.empty());
        workspace.update(new RunController(run).view());
        assertTrue(workspace.frame(100, 12, true, "").lines().get(3).toString().contains("p Pause"));
        run.ready = true; run.snapshot = null; workspace.update(new RunController(run).view());
        String preflight = workspace.frame(100, 12, true, "").lines().get(3).toString();
        assertFalse(preflight.contains("Pause")); assertFalse(preflight.contains("Save snapshot"));
        assertTrue(preflight.contains("Enter Start"));
        assertTrue(run.commands.isEmpty());
    }

    @Test void aFinishedRunOffersOnlyConfirmedSnapshotCopiesAndNeverItsOriginalRestoreInput() {
        var run = new FakeRunSession(); run.done = true;
        var options = CliOptions.parse("resume", "--run", "original.synmodel");
        var workspace = new RunWorkspace(options); workspace.update(new RunController(run).view());
        assertNull(workspace.savedSnapshot()); assertEquals(Path.of("original.synmodel"), workspace.resumePath());
        assertFalse(workspace.frame(100, 18, true, "").lines().get(3).toString().contains("Save snapshot"));
        assertTrue(String.join("\n", workspace.content(100)).contains("No snapshot was saved"));
        run.automaticExports = List.of(new RunExport(1, 'w', Path.of("pending.synmodel"), RunExport.Status.PENDING, "pending"),
                new RunExport(2, 'w', Path.of("failed.synmodel"), RunExport.Status.FAILED, "failed"));
        workspace.update(new RunController(run).view()); assertNull(workspace.savedSnapshot());
        run.automaticExports = List.of(new RunExport(3, 'w', Path.of("final.synmodel"), RunExport.Status.SAVED, "saved"));
        workspace.update(new RunController(run).view());
        String controls = workspace.frame(100, 18, true, "").lines().get(3).toString();
        assertTrue(controls.contains("w Save snapshot copy"));
        assertFalse(controls.contains("Pause")); assertFalse(controls.contains("r Resume"));
        assertEquals(Path.of("final.synmodel"), workspace.savedSnapshot());
        assertTrue(run.commands.isEmpty());
    }

    @Test void weightedMetricsStaySeparateFromRawLossAndEmptyCountsAndNonfiniteValuesAreHonest() {
        var run = new FakeRunSession();
        var metrics = new RunMetrics(RunStage.TRAINING,
                new MetricProgress(2, List.of(new MetricTotal("loss", 56, 3), new MetricTotal("empty", 0, 0), new MetricTotal("overflow", Double.POSITIVE_INFINITY, 1))),
                Optional.empty(), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of());
        run.snapshot = new RunSnapshot(RunPhase.RUNNING, RunOptions.epochs(3), 0, 2, 3, 6,
                new RunProgress(2, 4, 1_000_000_000, OptionalDouble.of(28.5), 57, 2), Optional.empty(), metrics);
        var workspace = workspace(run, false);
        String overview = String.join("\n", workspace.content(100));
        assertTrue(overview.contains("loss = 18.6667 | count 3"));
        assertTrue(overview.contains("empty = - | count 0"));
        assertTrue(overview.contains("overflow = Infinity"));
        assertTrue(overview.contains("raw batch loss (diagnostic): 28.5000"));
        workspace.handle(character('2'), 10, 100);
        assertTrue(String.join("\n", workspace.content(100)).contains("Raw batch-loss diagnostic"));
        assertTrue(run.commands.isEmpty());
    }

    @Test void predictionRequiresSuccessfulPublicationAndCleanupBeforeOfferingItsOutput() {
        var run = new FakeRunSession(); run.snapshot = null;
        run.prediction = new PredictionProgress(2, 2, 4, 4, false);
        var workspace = workspace(run, true);
        assertFalse(workspace.outputReady());
        assertTrue(String.join("\n", workspace.content(100)).contains("complete output file has not been confirmed"));
        run.prediction = new PredictionProgress(2, 2, 4, 4, true);
        workspace.update(new RunController(run, false).view());
        assertFalse(workspace.outputReady());
        run.done = true; workspace.update(new RunController(run, false).view());
        assertTrue(workspace.outputReady());
        run.code = 1; workspace.update(new RunController(run, false).view());
        assertFalse(workspace.outputReady());
        assertTrue(workspace.lifecycle().contains("FAILED"));
        assertThrows(IllegalArgumentException.class, () -> new PredictionProgress(1, 2, 2, 4, true));
    }

    @Test void experimentDetailsDescribeTheCurrentRunAndKeepStartInstructionsOutOfTheGlobalStatus() {
        var run = new FakeRunSession(); run.ready = true; run.snapshot = null;
        var workspace = workspace(run, false);
        assertEquals("PREFLIGHT READY | waiting to start", workspace.lifecycle());
        assertTrue(String.join("\n", workspace.homeDetails()).contains("Training has not started"));
        assertFalse(String.join("\n", workspace.homeDetails()).contains("final report"));
        run.ready = false; run.done = true; workspace.update(new RunController(run).view());
        assertTrue(String.join("\n", workspace.homeDetails()).contains("view the final report"));
        assertFalse(String.join("\n", workspace.homeDetails()).contains("Training has not started"));
    }

    @Test void restorePrefersTheLatestSuccessfulEndOfRunCheckpointAndRejectsOtherExportKinds() {
        var run = new FakeRunSession(); run.done = true;
        var controller = new RunController(run);
        var workspace = workspace(run, false);
        assertNull(workspace.resumePath());
        run.done = false;
        controller.save('w', Path.of("manual.synmodel"));
        run.saves.getLast().result().complete(Path.of("manual.synmodel")); controller.refresh();
        workspace.update(controller.view()); assertEquals(Path.of("manual.synmodel"), workspace.resumePath());
        run.automaticExports = List.of(new RunExport(0, 'w', Path.of("final.synmodel"), RunExport.Status.SAVED, "saved"),
                new RunExport(1, 'm', Path.of("model.synmodel"), RunExport.Status.SAVED, "saved"),
                new RunExport(2, 'w', Path.of("failed.synmodel"), RunExport.Status.FAILED, "disk full"));
        workspace.update(controller.view()); assertEquals(Path.of("final.synmodel"), workspace.resumePath());
        assertTrue(String.join("\n", workspace.details(false).lines()).contains("does not resume a closed"));
    }

    @Test void everyLiveAndFinalTabFitsTinyViewportsAndSanitizesDiagnostics() {
        for (boolean prediction : List.of(false, true)) {
            var run = new FakeRunSession();
            run.details.add("bad\033[2J\u202e 界a\u0301");
            run.code = 1; run.done = true;
            var workspace = workspace(run, prediction);
            for (int i = 0; i < workspace.tabs().size(); i++) {
                workspace.handle(character((char) ('1' + i)), 2, 40);
                for (int columns : new int[]{0, 1, 2, 8, 40, 80, 160}) for (int rows : new int[]{0, 1, 2, 3, 4, 6, 15, 34}) {
                    for (boolean live : List.of(false, true)) {
                        var frame = workspace.frame(columns, rows, live, "Error:\033[2J\u202e");
                        assertEquals(rows, frame.lines().size());
                        for (var line : frame.lines()) {
                            assertTrue(line.columnLength() <= Math.max(0, columns - 1));
                            assertFalse(line.toString().contains("\033")); assertFalse(line.toString().contains("\u202e"));
                        }
                    }
                }
            }
            assertTrue(run.commands.isEmpty());
        }
        assertTrue(RunWorkspace.bar(Long.MAX_VALUE - 1, Long.MAX_VALUE, 80).length() <= 80);
        assertFalse(RunWorkspace.bar(Long.MAX_VALUE - 1, Long.MAX_VALUE, 80).contains("100%"));
    }

    @Test void finalReportsAreSeparateHomeActionsAndExistingNumberShortcutsStillConfigureWorkflows() {
        var training = new FakeRunSession(); training.done = true;
        var prediction = new FakeRunSession(); prediction.done = true;
        var home = new StudioHome();
        home.reports(workspace(training, false), workspace(prediction, true));
        home.completed(workspace(training, false));
        var entry = home.handle(key(TuiConsole.Kind.ENTER), 160, 34);
        assertTrue(entry.report());
        assertEquals(TuiNavigation.Task.RESUME, entry.task());
        var shortcut = home.handle(character('2'), 160, 34);
        assertFalse(shortcut.report()); assertEquals(TuiNavigation.Task.RESUME, shortcut.task());
        home.completed(workspace(prediction, true));
        assertTrue(home.handle(key(TuiConsole.Kind.ENTER), 160, 34).report());
        assertFalse(home.handle(character('3'), 160, 34).report());
        assertTrue(String.join("\n", home.frame(160, 34, "").lines()).contains("View last prediction"));
    }

    @Test void newTrainingContentLivesInRunsWhileItsConfigurationStaysInTraining() {
        var navigation = new TuiNavigation();
        try (var setup = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONFIGURATION)) {
            assertEquals(TuiNavigation.Section.TRAINING, setup.location().section());
            try (var run = navigation.enter(TuiNavigation.Task.TRAIN, TuiNavigation.Stage.CONTENT)) {
                assertEquals(TuiNavigation.Section.TRAINING, run.location().section());
            }
        }
    }

    private static RunWorkspace workspace(FakeRunSession run, boolean prediction) {
        var options = prediction ? CliOptions.parse("predict", "--model", "model", "--data", "data", "--output", "output")
                : CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "3");
        var result = new RunWorkspace(options); result.update(new RunController(run, !prediction).view()); return result;
    }
    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
    private static TuiConsole.Key character(char value) { return new TuiConsole.Key(TuiConsole.Kind.CHARACTER, value); }
}
