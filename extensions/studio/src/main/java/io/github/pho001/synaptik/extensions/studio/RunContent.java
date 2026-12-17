package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.MetricProgress;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import static io.github.pho001.synaptik.extensions.studio.InspectorContent.*;

/** Structured presentation of already published run telemetry. */
final class RunContent {
    private RunContent() {}

    static InspectorContent of(RunWorkspace run, int width) {
        var view = run.view();
        var options = run.options();
        var builder = new Builder();
        switch (run.tab()) {
            case OVERVIEW -> {
                var actions = new ArrayList<Item>();
                if (view.ready()) actions.add(new Action("start", run.startLabel(),
                        run.loadedCheckpoint() ? TuiTheme.Role.TRAINING_SNAPSHOT : TuiTheme.Role.ACCENT));
                else if (run.resultAvailable()) actions.add(new Action("result", "Review training result / choose active snapshot", TuiTheme.Role.TRAINING_SNAPSHOT));
                else if (run.outputReady()) actions.add(new Action("preview-output", "Preview output"));
                if (run.managed()) actions.add(new Action("plan", run.prediction() ? "Open prediction setup" : "Open training plan"));
                if (run.canPause()) actions.add(new Action("pause", "Pause training"));
                if (run.canContinue()) actions.add(new Action("continue", "Continue paused training"));
                if (run.canSaveTraining()) {
                    actions.add(new Action("save", "Save checkpoint...", TuiTheme.Role.TRAINING_SNAPSHOT));
                    actions.add(new Action("save-stop", "Save checkpoint & stop...", TuiTheme.Role.TRAINING_SNAPSHOT));
                }
                if (!view.done()) actions.add(new Action("stop", view.ready() ? "Cancel preflight" : "Stop " + (run.prediction() ? "prediction" : "training")));
                builder.section("Actions", actions);
                if (view.ready()) builder.section("Reviewed plan", List.of(
                        new Field("Model", String.valueOf(options.modelOrRun())),
                        new Field("Initial state", run.loadedCheckpoint()
                                ? "Saved weights, optimizer and data position"
                                : "Weights and optimizer stored in the model file, new run counters"),
                        new Field("Training source", String.valueOf(options.pipeline() == null ? options.data() : options.pipeline())),
                        new Field("Validation source", options.validationPipeline() != null ? options.validationPipeline().toString()
                                : options.validationData() != null ? options.validationData().toString() : "None"),
                        new Field("Target epochs", Long.toString(options.epochs())),
                        new Field("Device request", options.runtimeOptions().provider() + " / " + options.runtimeOptions().deviceType()),
                        new Field("Final checkpoint", options.checkpoint() == null ? "Review after training" : options.checkpoint().toString())));
                var snapshot = view.snapshot();
                if (run.prediction()) {
                    var progress = view.prediction();
                    builder.section("Prediction progress", progress == null ? List.of(new Note("Opening model and input batches..."))
                            : List.of(new Field("Evaluated batches", progress.completedBatches() + "/" + progress.batches()),
                                    new Field("Evaluated examples", progress.completedExamples() + "/" + progress.examples()),
                                    new Field("Output", progress.published() ? "Complete output file written." : "The complete output file has not been confirmed."),
                                    new Block(List.of(RunWorkspace.bar(progress.completedBatches(), progress.batches(), width - 2)))));
                } else if (snapshot == null) builder.section("Progress", List.of(new Note(view.ready()
                        ? "Setup checked. Select Start training now, or press Enter to begin compilation."
                        : view.done() ? "Closed before training telemetry became available." : "Preparing sources and training program...")));
                else {
                    long total = snapshot.options().epochs();
                    long completed = snapshot.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(snapshot.epoch());
                    builder.section("Progress", List.of(new Field("Epoch", Math.min(total, snapshot.epoch() + 1) + "/" + total),
                            new Field("Completed epochs", Long.toString(completed)), new Field("Remaining epochs", Long.toString(Math.max(0, total - completed))),
                            new Field("Training batches", snapshot.position() + "/" + snapshot.batchesPerEpoch()),
                            new Block(List.of(RunWorkspace.bar(snapshot.position(), snapshot.batchesPerEpoch(), width - 2)))));
                    snapshot.metrics().validation().ifPresent(validation -> builder.section("Validation progress", List.of(
                            new Field("Batches", validation.position() + "/" + validation.batchesPerEpoch()),
                            new Field("Examples", validation.completedExamples() + "/" + validation.examplesPerEpoch()))));
                    builder.section("Loss / epoch", List.of(new Block(LossChart.render(snapshot, width - 2), true)));
                    builder.section("Weighted training metrics", metrics(snapshot.metrics().training()));
                    snapshot.metrics().validation().ifPresent(validation -> builder.section("Weighted validation metrics", metrics(validation.metrics())));
                    var progress = snapshot.progress();
                    double seconds = progress.activeNanos() / 1e9;
                    var performance = new ArrayList<Item>(List.of(new Field("Committed batches", Long.toString(progress.completedBatches())),
                            new Field("Committed examples", Long.toString(progress.completedExamples())),
                            new Field("Active time", number(seconds) + " s"),
                            new Field("Examples / s", seconds == 0 ? "Unavailable" : number(progress.completedExamples() / seconds)),
                            new Field("Raw batch loss", progress.lastLoss().isPresent() ? number(progress.lastLoss().getAsDouble()) : "Unavailable"),
                            new Note("Raw batch loss is a diagnostic; the loss chart uses weighted loss.")));
                    snapshot.metrics().learningRate().ifPresent(rate -> performance.add(new Field("Next learning rate", number(rate.rate()))));
                    snapshot.metrics().accumulation().ifPresent(accumulation -> {
                        performance.add(new Field("Pending microbatches", Long.toString(accumulation.pendingBatches())));
                        performance.add(new Field("Optimizer updates", Long.toString(accumulation.optimizerUpdates())));
                    });
                    builder.section("Performance", performance);
                    snapshot.failure().ifPresent(failure -> builder.section("Failure", List.of(new Note(failure, TuiTheme.Role.ERROR))));
                }
                builder.section("Sources", List.of(new Field("Model / checkpoint", String.valueOf(options.modelOrRun())),
                        new Field("Training / input", String.valueOf(options.pipeline() == null ? options.data() : options.pipeline())),
                        new Field("Validation", options.validationPipeline() != null ? options.validationPipeline().toString()
                                : options.validationData() != null ? options.validationData().toString() : "None")));
                if (run.prediction()) builder.section("Output", List.of(new Field("Destination", String.valueOf(options.output())),
                        new Note(run.outputReady() ? "v previews the saved predictions." : "Output preview is available after successful completion.")));
                else if (view.done()) builder.section("Saved snapshot", List.of(new Note(run.savedSnapshot() == null
                        ? "No snapshot was saved. Configure a checkpoint destination for further training."
                        : "Saved training snapshot: " + run.savedSnapshot())));
            }
            case METRICS -> {
                if (view.snapshot() == null) builder.section("Metrics", List.of(new Note("Metrics become available after training initialization.")));
                else {
                    var snapshot = view.snapshot();
                    var telemetry = snapshot.metrics();
                    builder.section("Weighted training metrics", metrics(telemetry.training()));
                    telemetry.validation().ifPresent(validation -> builder.section("Weighted validation metrics", metrics(validation.metrics())));
                    telemetry.lastEpoch().ifPresent(epoch -> {
                        builder.section("Latest completed epoch", List.of(new Field("Epoch", Long.toString(epoch.epoch() + 1))));
                        builder.section("Completed training metrics", metrics(epoch.training()));
                        epoch.validation().ifPresent(validation -> builder.section("Completed validation metrics", metrics(validation)));
                    });
                    var progress = snapshot.progress();
                    builder.section("Raw batch-loss diagnostic", List.of(
                            new Field("Last batch", progress.lastLoss().isPresent() ? number(progress.lastLoss().getAsDouble()) : "Unavailable"),
                            new Field("Epoch batch mean", progress.epochLossCount() == 0 ? "Unavailable" : number(progress.epochLossSum() / progress.epochLossCount())),
                            new Note("This unweighted batch diagnostic is separate from the weighted metrics above.")));
                    telemetry.learningRate().ifPresent(rate -> builder.section("Learning rate", List.of(
                            new Field("Next rate", number(rate.rate())), new Field("Base rate", number(rate.baseRate())),
                            new Field("Schedule factor", number(rate.factor())), new Field("Optimizer updates", Long.toString(rate.updates())))));
                    telemetry.accumulation().ifPresent(accumulation -> builder.section("Gradient accumulation", List.of(
                            new Field("Mode", "SUM"), new Field("Window", snapshot.options().accumulationSteps() + " microbatches"),
                            new Field("Pending microbatches", Long.toString(accumulation.pendingBatches())),
                            new Field("Optimizer updates", Long.toString(accumulation.optimizerUpdates())))));
                    snapshot.options().monitor().ifPresent(policy -> {
                        var state = telemetry.monitor().orElseThrow();
                        builder.section("Validation monitor", List.of(new Field("Metric", policy.metric()), new Field("Direction", policy.direction().toString()),
                                new Field("Minimum improvement", number(policy.minDelta())),
                                new Field("Best value", state.bestValue().isPresent() ? number(state.bestValue().getAsDouble()) : "Unavailable"),
                                new Field("Best epoch", state.bestEpoch().isPresent() ? Long.toString(state.bestEpoch().getAsLong() + 1) : "Unavailable"),
                                new Field("Bad epochs", Long.toString(state.badEpochs())),
                                new Field("Patience", policy.patience().isPresent() ? Long.toString(policy.patience().getAsLong()) : "Disabled"),
                                new Field("Best checkpoint", policy.bestCheckpoint().map(Object::toString).orElse("Not configured"))));
                    });
                    snapshot.options().plateau().ifPresent(policy -> {
                        var state = telemetry.plateau().orElseThrow();
                        builder.section("Learning rate plateau", List.of(new Field("Metric", policy.metric()), new Field("Direction", policy.direction().toString()),
                                new Field("Reduction factor", number(policy.factor())), new Field("Minimum improvement", number(policy.minDelta())),
                                new Field("Minimum base rate", number(policy.minRate())),
                                new Field("Best value", state.history().bestValue().isPresent() ? number(state.history().bestValue().getAsDouble()) : "Unavailable"),
                                new Field("Bad epochs", state.history().badEpochs() + "/" + policy.patience()),
                                new Field("Reductions", Long.toString(state.reductions()))));
                    });
                }
            }
            case TRACE -> builder.section("Execution phases", List.of(new Note("Phase durations overlap; they do not add up to wall time."),
                    new Table(List.of("Phase", "Calls", "Time (ms)", "Bytes", "Hits", "Failures", "Rejected"), view.trace().stream().map(phase ->
                            List.of(phase.phase().toString(), Long.toString(phase.count()), number(phase.elapsedNanos() / 1e6), Long.toString(phase.bytes()),
                                    Long.toString(phase.cacheHits()), Long.toString(phase.failures()), Long.toString(phase.rejections()))).toList())));
            case SAVES -> {
                builder.section("Interactive exports", receipts(view.exports()));
                var targets = new ArrayList<Item>();
                targets.add(new Field("Pending exports", Integer.toString(view.pendingExports())));
                targets.add(new Field("Training snapshot", options.checkpoint() == null ? "Not configured" : options.checkpoint().toString()));
                targets.add(new Field("Model", options.saveModel() == null ? "Not configured" : options.saveModel().toString()));
                targets.add(new Field("Inference", options.saveInference() == null ? "Not configured" : options.saveInference().toString()));
                builder.section("Automatic save destinations", targets).section("Automatic exports", receipts(view.automaticExports()));
                var monitor = view.snapshot() == null ? options.monitor() : view.snapshot().options().monitor().orElse(null);
                if (monitor != null && monitor.bestCheckpoint().isPresent()) builder.section("Best checkpoint", List.of(
                        new Field("Destination", monitor.bestCheckpoint().orElseThrow().toString()), new Note("Validation decisions are shown in Metrics.")));
                builder.section("Resume", List.of(new Note("SAVED confirms successful writing. PENDING is a request."),
                        new Note("Use a full .synmodel checkpoint to restore model, optimizer, progress, data configuration and sampler.")));
            }
            case SETUP, OUTPUT -> {
                if (run.tab() == RunWorkspace.Tab.OUTPUT && run.outputReady())
                    builder.section("Actions", List.of(new Action("preview-output", "Preview output")));
                builderSections(builder, ReportContent.of(run.tab() == RunWorkspace.Tab.SETUP ? "Execution plan" : "Prediction output", run.rawContent(width)));
            }
            case RESULT -> {
                var actions = new ArrayList<Item>();
                if (run.resultAvailable()) actions.add(new Action("result", "Review training result / choose active snapshot", TuiTheme.Role.TRAINING_SNAPSHOT));
                if (view.done() && run.savedSnapshot() != null) actions.add(new Action("save", "Save snapshot copy...", TuiTheme.Role.TRAINING_SNAPSHOT));
                if (run.managed()) actions.add(new Action("plan", "Open training plan"));
                builder.section("Actions", actions);
                var snapshot = view.snapshot();
                var details = new ArrayList<Item>();
                details.add(new Field("Source model or checkpoint", String.valueOf(run.options().modelOrRun())));
                details.add(new Field("Status", run.lifecycle()));
                if (snapshot != null) {
                    long completed = snapshot.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(snapshot.epoch());
                    details.add(new Field("Completed epochs", completed + " / " + snapshot.options().epochs()));
                    details.add(new Block(LossChart.render(snapshot, width - 2), true));
                }
                if (run.savedSnapshot() != null) details.add(new Field("Saved snapshot", run.savedSnapshot().toString()));
                builder.section("Training result", details);
            }
        }
        return builder.build();
    }

    private static List<Item> metrics(MetricProgress progress) {
        return List.of(new Field("Observed batches", Long.toString(progress.observedBatches())),
                new Table(List.of("Metric", "Value", "Contributing count"), progress.totals().stream().map(metric ->
                List.of(metric.name(), metric.value().isPresent() ? number(metric.value().getAsDouble()) : "Unavailable", Long.toString(metric.count()))).toList()));
    }
    private static List<Item> receipts(List<RunExport> exports) {
        if (exports.isEmpty()) return List.of(new Note("No exports recorded."));
        var items = new ArrayList<Item>();
        for (var export : exports) {
            items.add(new Tensor("[" + export.status() + "] " + RunController.exportName(export.kind()), export.destination().toString(), export.message(),
                    switch (export.status()) { case SAVED -> TuiTheme.Role.SUCCESS; case FAILED -> TuiTheme.Role.ERROR; default -> TuiTheme.Role.WARNING; }));
        }
        return items;
    }
    private static void builderSections(Builder builder, InspectorContent content) { content.sections().forEach(section -> builder.section(section.title(), section.items())); }
    private static String number(double value) { return String.format(Locale.ROOT, "%.6g", value); }
}
