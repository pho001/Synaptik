package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.*;
import org.junit.jupiter.api.Test;
import java.util.ArrayList;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import static org.junit.jupiter.api.Assertions.*;

class FrontendTest {
    @Test void parserPreservesPathsSamplerAndOutputPolicy() {
        var options = CliOptions.parse("train", "--model", "model with spaces", "--data", "dataset", "--validation-data", "validation with spaces", "--epochs", "3",
                "--seed", "-9223372036854775808", "--shuffle", "--start-paused", "--checkpoint", "saved run.synmodel");
        assertEquals(Path.of("model with spaces"), options.model());
        assertEquals(Path.of("validation with spaces"), options.validationData());
        assertEquals(3, options.epochs());
        assertEquals(Long.MIN_VALUE, options.seed());
        assertTrue(options.shuffle());
        assertTrue(options.startPaused());
        assertEquals(Path.of("saved run.synmodel"), options.checkpoint());
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d", "--seed", "1"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d", "--epochs", "0"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("predict", "--model", "m", "--data", "d", "--output", "./d"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("inspect", "--model", "m", "--model", "other"));
    }

    @Test void validationParserProtectsInputsAndCommandBoundaries() {
        var resume = CliOptions.parse("resume", "--run", "run", "--data", "train", "--validation-data", "validation");
        assertEquals(Path.of("validation"), resume.validationData());
        assertNull(CliOptions.parse("train", "--model", "m", "--data", "d", "--epochs", "1").validationData());
        for (String output : List.of("--checkpoint", "--save-model", "--save-inference")) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                    "--validation-data", "validation", "--epochs", "1", output, "./validation"));
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d",
                    "--validation-data", "validation", output, "./validation"));
        }
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d", "--validation-data"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d",
                "--validation-data", "v", "--validation-data", "other"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("predict", "--model", "m", "--data", "d", "--output", "o",
                "--validation-data", "v"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("inspect", "--model", "m", "--validation-data", "v"));
    }

    @Test void monitorParserValidatesPolicyDependenciesAndResumeCannotOverrideIt() {
        var defaults = CliOptions.parse("train", "--model", "m", "--data", "d", "--validation-data", "v",
                "--epochs", "50", "--monitor", "loss");
        assertEquals(ValidationMonitor.minimize("loss"), defaults.monitor());
        var configured = CliOptions.parse("train", "--model", "m", "--data", "d", "--validation-data", "v",
                "--epochs", "50", "--monitor", "loss", "--monitor-mode", "max", "--min-delta", ".01",
                "--patience", "5", "--best-checkpoint", "best run.synmodel");
        assertEquals(ValidationMonitor.maximize("loss").minDelta(.01).patience(5).saveBest(Path.of("best run.synmodel")), configured.monitor());
        for (var pair : List.of(List.of("--monitor-mode", "min"), List.of("--min-delta", "0"),
                List.of("--patience", "1"), List.of("--best-checkpoint", "best.synmodel"))) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                    "--validation-data", "v", "--epochs", "2", pair.getFirst(), pair.getLast()));
        }
        for (var pair : List.of(List.of("--monitor", "loss"), List.of("--monitor-mode", "max"),
                List.of("--min-delta", ".1"), List.of("--patience", "2"), List.of("--best-checkpoint", "best.synmodel"))) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d",
                    "--validation-data", "v", pair.getFirst(), pair.getLast()));
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("predict", "--model", "m", "--data", "d",
                    "--output", "o", pair.getFirst(), pair.getLast()));
        }
        for (var pair : List.of(List.of("--monitor-mode", "sideways"), List.of("--min-delta", "-1"),
                List.of("--min-delta", "NaN"), List.of("--min-delta", "Infinity"), List.of("--min-delta", "no"),
                List.of("--patience", "0"), List.of("--patience", "-1"), List.of("--patience", "1.5"))) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                    "--validation-data", "v", "--epochs", "2", "--monitor", "loss", pair.getFirst(), pair.getLast()));
        }
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                "--epochs", "2", "--monitor", "loss"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                "--validation-data", "v", "--epochs", "2", "--monitor", " "));
    }

    @Test void bestPathCannotOverwriteAnyInputOrLatestExportIncludingOnResume() {
        for (String collision : List.of("./m", "./d", "./v", "./latest.synmodel", "./model-out.synmodel", "./inference-out.synmodel")) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                    "--validation-data", "v", "--epochs", "2", "--monitor", "loss", "--best-checkpoint", collision,
                    "--checkpoint", "latest.synmodel", "--save-model", "model-out.synmodel", "--save-inference", "inference-out.synmodel"));
        }
        var resume = CliOptions.parse("resume", "--run", "best.synmodel", "--data", "d", "--validation-data", "v", "--checkpoint", "last.synmodel");
        assertDoesNotThrow(() -> resume.validateOutputs(java.util.Set.of(), ValidationMonitor.minimize("loss").saveBest(Path.of("./best.synmodel"))));
        for (String collision : List.of("./d", "./v", "./last.synmodel")) {
            assertThrows(IllegalArgumentException.class,
                    () -> resume.validateOutputs(java.util.Set.of(), ValidationMonitor.minimize("loss").saveBest(Path.of(collision))));
        }
    }

    @Test void monitorReportShowsDetachedBestPatienceAndEarlyStopWithoutClaimingASave() {
        var policy = ValidationMonitor.minimize("loss").minDelta(.1).patience(2).saveBest(Path.of("best.synmodel"));
        var totals = new MetricProgress(1, List.of(new MetricTotal("loss", 5, 1), new MetricTotal("empty", 0, 0)));
        var validation = new ValidationProgress(1, 1, 1, 1, 0, totals);
        var progress = new RunProgress(3, 3, 0, OptionalDouble.empty(), 0, 0);
        var state = new MonitorState(2, OptionalDouble.of(4), OptionalLong.of(0), 2);
        var epochSummary = new EpochMetrics(2, totals, Optional.of(totals), OptionalDouble.empty());
        var metrics = new RunMetrics(RunStage.VALIDATION, totals, Optional.of(validation),
                Optional.of(epochSummary), Optional.of(state),
                Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of(LossPoint.from(epochSummary)));
        var snapshot = new RunSnapshot(RunPhase.EARLY_STOPPED, RunOptions.epochs(10).monitor(policy),
                2, 1, 1, 1, progress, Optional.empty(), metrics);
        String report = String.join("\n", TuiView.report(snapshot));
        assertTrue(report.contains("EARLY_STOPPED"));
        assertTrue(report.contains("Validation monitor loss | MIN | min delta 0.100000"));
        assertTrue(report.contains("Monitor best 4.00000 | epoch 0 (0-based) | bad epochs 2/2"));
        assertTrue(report.contains("Best checkpoint target: " + policy.bestCheckpoint().orElseThrow()));
        assertTrue(report.contains("Early stop:"));
        assertTrue(report.contains("keeping current weights"));
        assertTrue(report.contains("val_empty: - | count 0"));
        assertFalse(report.contains("Saved"));

        var initialMetrics = new RunMetrics(RunStage.TRAINING, new MetricProgress(0, List.of()),
                Optional.of(new ValidationProgress(0, 1, 1, 0, 0, new MetricProgress(0, List.of()))),
                Optional.empty(), Optional.of(MonitorState.initial()),
                Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of());
        var initial = new RunSnapshot(RunPhase.PAUSED, RunOptions.epochs(10).monitor(policy), 0, 0, 1, 1,
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0), Optional.empty(), initialMetrics);
        String initialReport = String.join("\n", TuiView.report(initial));
        assertTrue(initialReport.contains("Monitor best - | epoch - (0-based) | bad epochs 0/2"));
        assertFalse(initialReport.contains("Saved"));
    }

    @Test void reportUsesDetachedWeightedMetricsAndSeparatesRawLoss() {
        var totals = new ArrayList<>(List.of(new MetricTotal("loss", 56, 3), new MetricTotal("empty", 0, 0),
                new MetricTotal("nonfinite", Double.NaN, 1)));
        var training = new MetricProgress(2, totals);
        var validationTotals = new ArrayList<>(List.of(new MetricTotal("loss", 83, 3),
                new MetricTotal("empty", 0, 0), new MetricTotal("nonfinite", Double.POSITIVE_INFINITY, 1)));
        var validation = new MetricProgress(2, validationTotals);
        var epoch = new EpochMetrics(0, training, Optional.of(validation), OptionalDouble.of(28.5));
        var metrics = new RunMetrics(RunStage.VALIDATION, training,
                Optional.of(new ValidationProgress(2, 2, 4, 4, 100, validation)), Optional.of(epoch),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of(LossPoint.from(epoch)));
        var snapshot = new RunSnapshot(RunPhase.PAUSED, RunOptions.epochs(2), 0, 2, 2, 4,
                new RunProgress(2, 4, 100, OptionalDouble.of(52), 57, 2), Optional.empty(), metrics);
        totals.clear();
        validationTotals.clear();
        var report = TuiView.report(snapshot);
        assertEquals(3, snapshot.metrics().training().totals().size());
        assertThrows(UnsupportedOperationException.class, () -> snapshot.metrics().training().totals().clear());
        assertThrows(UnsupportedOperationException.class, () -> report.clear());
        String text = String.join("\n", report);
        assertTrue(text.contains(RunStage.VALIDATION.toString()));
        assertTrue(text.contains("train_loss: 18.6667"));
        assertTrue(text.contains("val_loss: 27.6667"));
        assertTrue(text.contains("train_empty: -"));
        assertTrue(text.contains("train_nonfinite: NaN"));
        assertTrue(text.contains("val_nonfinite: Infinity"));
        assertEquals(28.5, snapshot.metrics().lastEpoch().orElseThrow().trainingBatchMean().orElseThrow());
        assertTrue(text.contains("28.5000"));
    }

    @Test void viewportAlwaysFitsAndKeepsControlsAccessible() {
        var progress = new RunProgress(3, 12, 1_000_000_000, OptionalDouble.of(Double.NaN), Double.POSITIVE_INFINITY, 3);
        var weighted = new MetricProgress(3, List.of(new MetricTotal("loss\033[2J", Double.NaN, 1)));
        var metrics = new RunMetrics(RunStage.VALIDATION, weighted,
                Optional.of(new ValidationProgress(3, 8, 32, 12, 100, weighted)), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of());
        var snapshot = new RunSnapshot(RunPhase.PAUSED, RunOptions.epochs(2), 0, 8, 8, 32, progress, Optional.empty(), metrics);
        var workspace = new RunWorkspace(CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "2"));
        workspace.update(new RunController.View(snapshot, List.of(), "bad\033[2J\rtitle", List.of("界界界"),
                false, false, "notice", 0, null, List.of(), List.of(), 0));
        workspace.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, '2'), 20, 160);
        for (int rows = 0; rows < 12; rows++) {
            for (int columns = 1; columns < 80; columns++) {
                var frame = workspace.frame(columns, rows, true, "");
                assertEquals(rows, frame.lines().size());
                for (String line : frame.lines().stream().map(Object::toString).toList()) {
                    assertFalse(line.contains("\033"));
                    assertFalse(line.contains("\r"));
                    assertTrue(line.codePoints().map(cp -> Math.max(0, org.jline.utils.WCWidth.wcwidth(cp))).sum() <= columns - 1);
                }
            }
        }
        assertTrue(String.join(" ", workspace.frame(160, 30, true, "").lines()).contains("NaN"));
        assertEquals("界", TuiView.clip("界界", 3));
        assertFalse(TuiView.clip("abc\u202edef", 80).contains("\u202e"));
    }

    @Test void formEditsUnicodeWithoutSplittingSurrogatesAndUsesSharedParser() {
        var form = new TuiForm("inspect");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, 0x1f600));
        form.handle(new TuiConsole.Key(TuiConsole.Kind.BACKSPACE, 0));
        for (int cp : "model file".codePoints().toArray()) form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, cp));
        assertEquals(Path.of("model file"), form.options().model());
        form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, 27));
        assertEquals(Path.of("model file"), form.options().model());
    }

    @Test void trainAndResumeFormsIncludeOptionalLabeledValidationSource() {
        for (String command : List.of("train", "resume")) {
            var form = new TuiForm(command);
            enter(form, "artifact");
            form.focus("data");
            enter(form, "training");
            assertNull(form.options().validationData());
            form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
            enter(form, "validation labels");
            assertEquals(Path.of("validation labels"), form.options().validationData());
            assertEquals(Path.of("training"), form.options().data());
        }
    }

    @Test void trainingFormHasOptionalMonitorFieldsWithoutInjectingDependentDefaults() {
        var form = new TuiForm("train");
        enter(form, "m");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, "d");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, "v");
        assertNull(form.options().monitor());
        for (int i = 0; i < 8; i++) form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, "loss");
        assertEquals(ValidationMonitor.minimize("loss"), form.options().monitor());
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, "max");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, ".1");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, "3");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, "best.synmodel");
        assertEquals(ValidationMonitor.maximize("loss").minDelta(.1).patience(3).saveBest(Path.of("best.synmodel")), form.options().monitor());
        assertFalse(new TuiForm("resume").names().contains("monitor"));
    }

    @Test void plateauParserKeepsPoliciesIndependentAndRejectsResumeAndScheduleOverrides() {
        var defaults = CliOptions.parse("train", "--model", "m", "--data", "d", "--validation-data", "v",
                "--epochs", "8", "--plateau", "loss");
        assertEquals(ReduceLROnPlateau.minimize("loss"), defaults.plateau());
        assertNull(defaults.monitor());
        var configured = CliOptions.parse("train", "--model", "m", "--data", "d", "--validation-data", "v", "--epochs", "8",
                "--monitor", "accuracy", "--patience", "7", "--plateau", "loss", "--plateau-mode", "max",
                "--plateau-factor", ".25", "--plateau-patience", "2", "--plateau-min-delta", ".1", "--plateau-min-rate", ".001");
        assertEquals(ReduceLROnPlateau.maximize("loss").factor(.25).patience(2).minDelta(.1).minRate(.001), configured.plateau());
        assertEquals(7, configured.monitor().patience().orElseThrow());
        for (var pair : List.of(List.of("--plateau-mode", "min"), List.of("--plateau-factor", ".5"),
                List.of("--plateau-patience", "2"), List.of("--plateau-min-delta", "0"), List.of("--plateau-min-rate", "0"))) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                    "--epochs", "2", "--validation-data", "v", pair.getFirst(), pair.getLast()));
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d",
                    pair.getFirst(), pair.getLast()));
        }
        for (var pair : List.of(List.of("--plateau-mode", "bad"), List.of("--plateau-factor", "0"), List.of("--plateau-factor", "1"),
                List.of("--plateau-factor", "NaN"), List.of("--plateau-patience", "0"), List.of("--plateau-min-delta", "-1"),
                List.of("--plateau-min-rate", "Infinity"), List.of("--plateau-min-rate", "no"))) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d",
                    "--epochs", "2", "--validation-data", "v", "--plateau", "loss", pair.getFirst(), pair.getLast()));
        }
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d", "--plateau", "loss"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d", "--epochs", "2", "--plateau", "loss"));
        for (String flag : List.of("--warmup-steps", "--total-steps", "--min-ratio", "--learning-rate")) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--data", "d", "--epochs", "2", flag, "1"));
        }
    }

    @Test void plateauFormFieldsStayVisibleInSmallViewportAndLeaveDependentDefaultsAbsent() {
        var form = new TuiForm("train");
        enter(form, "m");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0)); enter(form, "d");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0)); enter(form, "v");
        assertNull(form.options().plateau());
        focus(form, "plateau");
        enter(form, "loss");
        assertEquals(ReduceLROnPlateau.minimize("loss"), form.options().plateau());
        var editor = new ConfigurationEditor(form);
        for (String field : List.of("plateau", "plateau-mode", "plateau-factor", "plateau-patience", "plateau-min-delta", "plateau-min-rate")) {
            focus(editor, field);
            for (int rows = 6; rows <= 12; rows++) {
                var frame = editor.frame(100, rows, "");
                assertEquals(rows, frame.lines().size());
                assertTrue(frame.lines().stream().anyMatch(line -> line.toString().startsWith("> ")));
            }
        }
        assertFalse(new TuiForm("resume").names().contains("plateau"));
    }

    @Test void schedulerReportShowsAcceptedUpdatesAndIndependentControllerPatience() {
        var policy = ReduceLROnPlateau.minimize("loss").patience(2);
        var options = RunOptions.epochs(8).monitor(ValidationMonitor.minimize("loss").patience(5)).reduceOnPlateau(policy);
        var totals = new MetricProgress(1, List.of(new MetricTotal("loss", 3, 1)));
        var history = new MonitorState(2, OptionalDouble.of(1), OptionalLong.of(0), 1);
        var epochSummary = new EpochMetrics(2, totals, Optional.of(totals), OptionalDouble.of(3));
        var metrics = new RunMetrics(RunStage.VALIDATION, totals,
                Optional.of(new ValidationProgress(1, 1, 1, 1, 0, totals)),
                Optional.of(epochSummary),
                Optional.of(new MonitorState(2, OptionalDouble.of(1), OptionalLong.of(0), 2)),
                Optional.of(new io.github.pho001.synaptik.training.schedule.LearningRateState(7, .1, .5)),
                Optional.of(new PlateauState(history, 1)),
                Optional.empty(), java.util.List.of(LossPoint.from(epochSummary)));
        var snapshot = new RunSnapshot(RunPhase.PAUSED, options, 2, 1, 1, 1,
                new RunProgress(3, 3, 0, OptionalDouble.of(3), 3, 1), Optional.empty(), metrics);
        String report = String.join("\n", TuiView.report(snapshot));
        assertTrue(report.contains("Next learning rate 0.0500000 | base 0.100000"));
        assertTrue(report.contains("accepted optimizer updates 7"));
        assertTrue(report.contains("bad epochs 2/5"));
        assertTrue(report.contains("bad epochs 1/2 | reductions 1"));
    }

    @Test void accumulationParserIsPositiveTrainOnlyAndResumeUsesSavedWindow() {
        assertEquals(1, CliOptions.parse("train", "--model", "m", "--data", "d", "--epochs", "1").accumulationSteps());
        assertEquals(7, CliOptions.parse("train", "--model", "m", "--data", "d", "--epochs", "1",
                "--accumulation-steps", "7").accumulationSteps());
        for (String invalid : List.of("0", "-1", "2147483648", "1.5", "bad")) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m",
                    "--data", "d", "--epochs", "1", "--accumulation-steps", invalid));
        }
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("resume", "--run", "r", "--data", "d",
                "--accumulation-steps", "1"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("predict", "--model", "m", "--data", "d",
                "--output", "o", "--accumulation-steps", "2"));
        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("inspect", "--model", "m",
                "--accumulation-steps", "2"));
    }

    @Test void accumulationFormScrollsToOptionalWindowWithoutAddingResumeOverrides() {
        var form = new TuiForm("train");
        enter(form, "m");
        form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        enter(form, "d");
        assertEquals(1, form.options().accumulationSteps());
        focus(form, "accumulation-steps");
        var editor = new ConfigurationEditor(form);
        for (int rows = 6; rows <= 12; rows++) {
            var frame = editor.frame(120, rows, "");
            assertTrue(frame.lines().stream().anyMatch(line -> line.toString().startsWith("> ")));
        }
        enter(form, "4");
        assertEquals(4, form.options().accumulationSteps());
        assertFalse(new TuiForm("resume").names().contains("accumulation-steps"));
    }

    @Test void accumulationReportSeparatesCommittedMicrobatchesPendingAndAcceptedSteps() {
        var metrics = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(), Optional.empty(), Optional.empty(),
                Optional.empty(), Optional.of(new io.github.pho001.synaptik.training.schedule.LearningRateState(9, .1, .5)),
                Optional.empty(), Optional.of(new io.github.pho001.synaptik.training.AccumulationState(9, 2)), java.util.List.of());
        var snapshot = new RunSnapshot(RunPhase.PAUSED, new RunOptions(2).accumulationSteps(4), 0, 3, 5, 5,
                new RunProgress(3, 3, 0, OptionalDouble.empty(), 0, 0), Optional.empty(), metrics);
        String report = String.join("\n", TuiView.report(snapshot));
        assertTrue(report.contains("Committed train batches 3"));
        assertTrue(report.contains("Gradient accumulation SUM | window 4 microbatches"));
        assertTrue(report.contains("Pending gradient batches 2 | accepted optimizer updates 9"));
        assertTrue(report.contains("Next learning rate"));
    }

    private static void focus(TuiForm form, String name) {
        for (int i = 0; i < 64; i++) {
            if (form.selectedName().equals(name)) return;
            form.handle(new TuiConsole.Key(TuiConsole.Kind.TAB, 0));
        }
        fail("Field is not reachable: " + name);
    }

    private static void focus(ConfigurationEditor editor, String name) {
        editor.select(ConfigurationEditor.Section.POLICIES);
        for (int i = 0; i < 32; i++) {
            if (editor.selectedName().equals(name)) return;
            editor.handle(new TuiConsole.Key(TuiConsole.Kind.DOWN, 0), 1);
        }
        fail("Field is not reachable: " + name);
    }

    private static void enter(TuiForm form, String value) {
        value.codePoints().forEach(cp -> form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, cp)));
    }
}
