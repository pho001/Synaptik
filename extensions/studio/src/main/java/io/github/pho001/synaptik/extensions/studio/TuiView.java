package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.MetricProgress;
import io.github.pho001.synaptik.execution.run.RunSnapshot;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import org.jline.utils.WCWidth;
import org.jline.utils.AttributedString;

/** Pure value-only display. All rows are safe before they reach the terminal. */
final class TuiView {
    private TuiView() {}

    static List<String> runActionsBody(RunController.View view, List<String> labels, int selection, boolean prediction) {
        var lines = new ArrayList<String>();
        lines.add((prediction ? "PREDICTION ACTIONS / " : "CURRENT RUN ACTIONS / ") + view.status());
        lines.add("Actual phase: " + (view.snapshot() == null
                ? view.ready() ? "preflight ready" : view.done() ? "owner closed" : view.prediction() != null ? "prediction" : "initializing / compiling"
                : view.snapshot().phase()) + " | pending exports=" + view.pendingExports());
        lines.add(view.done() ? "Native owner is closed. Load stored artifacts to configure another run."
                : "Data is fixed for this run. Choose replacement data / pipeline in a new run after this owner closes.");
        for (int i = 0; i < labels.size(); i++) lines.add((i == selection ? "> " : "  ") + labels.get(i));
        return List.copyOf(lines);
    }

    static List<String> report(RunSnapshot snapshot) {
        var lines = new ArrayList<String>();
        var progress = snapshot.progress();
        var metrics = snapshot.metrics();
        lines.add(snapshot.phase() + " | " + metrics.stage() + " | epoch " + (snapshot.epoch() + 1) + "/" + snapshot.options().epochs()
                + " | next train batch " + snapshot.position() + "/" + snapshot.batchesPerEpoch() + " (0-based)");
        lines.add("Committed train batches " + progress.completedBatches() + " | examples " + progress.completedExamples());
        metrics.accumulation().ifPresent(accumulation -> {
            lines.add("Gradient accumulation SUM | window " + snapshot.options().accumulationSteps() + " microbatches");
            lines.add("Pending gradient batches " + accumulation.pendingBatches()
                    + " | accepted optimizer updates " + accumulation.optimizerUpdates());
        });
        lines.add("Raw batch-loss diagnostic: last " + (progress.lastLoss().isPresent() ? number(progress.lastLoss().getAsDouble()) : "-")
                + " | epoch batch mean " + (progress.epochLossCount() == 0 ? "-" : number(progress.epochLossSum() / progress.epochLossCount())));
        double seconds = progress.activeNanos() / 1e9;
        lines.add("Active " + number(seconds) + "s | train examples/s " + (seconds == 0 ? "-" : number(progress.completedExamples() / seconds)));
        metrics.learningRate().ifPresent(rate -> lines.add("Next learning rate " + number(rate.rate())
                + " | base " + number(rate.baseRate()) + " | schedule factor " + number(rate.factor())
                + " | accepted optimizer updates " + rate.updates()));
        namedMetrics(lines, "Current weighted training", "train_", metrics.training());
        metrics.validation().ifPresent(validation -> {
            lines.add("Validation next batch " + validation.position() + "/" + validation.batchesPerEpoch()
                    + " | examples " + validation.completedExamples() + "/" + validation.examplesPerEpoch()
                    + " | active " + number(validation.activeNanos() / 1e9) + "s");
            namedMetrics(lines, "Current/last weighted validation", "val_", validation.metrics());
        });
        metrics.lastEpoch().ifPresent(epoch -> {
            lines.add("Latest completed epoch " + epoch.epoch() + " (0-based):");
            namedMetrics(lines, "Completed weighted training", "train_", epoch.training());
            epoch.validation().ifPresent(validation -> namedMetrics(lines, "Completed weighted validation", "val_", validation));
            lines.add("Completed raw batch-loss mean diagnostic: "
                    + (epoch.trainingBatchMean().isPresent() ? number(epoch.trainingBatchMean().getAsDouble()) : "-"));
        });
        snapshot.options().monitor().ifPresent(policy -> {
            var state = metrics.monitor().orElseThrow();
            lines.add("Validation monitor " + policy.metric() + " | " + policy.direction()
                    + " | min delta " + number(policy.minDelta()));
            lines.add("Monitor best " + (state.bestValue().isPresent() ? number(state.bestValue().getAsDouble()) : "-")
                    + " | epoch " + (state.bestEpoch().isPresent() ? state.bestEpoch().getAsLong() : "-") + " (0-based)"
                    + " | bad epochs " + state.badEpochs() + "/"
                    + (policy.patience().isPresent() ? policy.patience().getAsLong() : "disabled"));
            lines.add("Best checkpoint target: " + policy.bestCheckpoint().map(Object::toString).orElse("disabled"));
            if (snapshot.phase() == io.github.pho001.synaptik.execution.run.RunPhase.EARLY_STOPPED) {
                lines.add("Early stop: validation " + policy.metric() + " did not improve by more than "
                        + number(policy.minDelta()) + " for " + state.badEpochs() + " nonempty epochs"
                        + " (patience " + policy.patience().orElseThrow() + "); keeping current weights");
            }
        });
        snapshot.options().plateau().ifPresent(policy -> {
            var state = metrics.plateau().orElseThrow();
            var history = state.history();
            lines.add("ReduceLROnPlateau " + policy.metric() + " | " + policy.direction()
                    + " | factor " + number(policy.factor()) + " | min delta " + number(policy.minDelta())
                    + " | minimum base " + number(policy.minRate()));
            lines.add("Plateau best " + (history.bestValue().isPresent() ? number(history.bestValue().getAsDouble()) : "-")
                    + " | epoch " + (history.bestEpoch().isPresent() ? history.bestEpoch().getAsLong() : "-") + " (0-based)"
                    + " | bad epochs " + history.badEpochs() + "/" + policy.patience()
                    + " | reductions " + state.reductions());
        });
        snapshot.failure().ifPresent(failure -> lines.add("Failure: " + failure));
        return List.copyOf(lines);
    }

    private static void namedMetrics(List<String> lines, String label, String prefix, MetricProgress progress) {
        if (progress.totals().isEmpty()) return;
        lines.add(label + " (observed batches " + progress.observedBatches() + "):");
        for (var metric : progress.totals()) {
            var value = metric.value();
            lines.add("  " + prefix + metric.name() + ": "
                    + (value.isPresent() ? number(value.getAsDouble()) : "-") + " | count " + metric.count());
        }
    }
    static TuiFrame page(List<String> body, TuiShortcuts shortcuts, String notice, int offset, int columns, int rows) {
        return page(body, shortcuts, notice, offset, 0, columns, rows);
    }

    static TuiFrame page(List<String> body, TuiShortcuts shortcuts, String notice, int offset, int horizontal, int columns, int rows) {
        String title = body.isEmpty() ? "SYNAPTIK" : body.getFirst();
        if (rows <= 0) return new TuiFrame(List.of(), shortcuts, title);
        int width = Math.max(0, columns - 1);
        var frame = new ArrayList<AttributedString>(rows);
        int contentRows = Math.max(0, rows - 2);
        int start = Math.min(Math.max(0, offset), Math.max(0, body.size() - contentRows));
        for (int i = 0; i < contentRows; i++) {
            String original = start + i < body.size() ? body.get(start + i) : "";
            String text = window(original, horizontal, width);
            frame.add(TuiTheme.content(text, width, start + i == 0, original.startsWith("> ")));
        }
        if (rows > 1) frame.add(TuiTheme.status(clip(notice, width), width));
        frame.add(TuiTheme.EMPTY);
        return new TuiFrame(frame, shortcuts, title);
    }

    static String diagnostic(Throwable failure) {
        String message = failure.getMessage();
        return clip(failure.getClass().getSimpleName() + ": " + (message == null ? "Operation failed" : message), 1024);
    }

    static String clip(String text, int columns) { return window(text, 0, columns); }

    /** Clips by display cells, without splitting code points or exposing terminal control sequences. */
    static String window(String text, int start, int columns) {
        if (text == null || columns <= 0) return "";
        start = Math.max(0, start);
        StringBuilder result = new StringBuilder();
        int column = 0;
        int used = 0;
        boolean visibleBase = false;
        for (int i = 0; i < text.length();) {
            int cp = text.codePointAt(i);
            i += Character.charCount(cp);
            int type = Character.getType(cp);
            if (Character.isISOControl(cp) || type == Character.FORMAT || type == Character.SURROGATE
                    || type == Character.LINE_SEPARATOR || type == Character.PARAGRAPH_SEPARATOR) cp = ' ';
            int width = Math.max(0, WCWidth.wcwidth(cp));
            if (width == 0) {
                if (visibleBase) result.appendCodePoint(cp);
                continue;
            }
            if (column + width <= start) {
                column += width;
                visibleBase = false;
                continue;
            }
            if (column < start) {
                int padding = Math.min(columns - used, column + width - start);
                result.repeat(' ', padding);
                used += padding;
                column += width;
                visibleBase = false;
                continue;
            }
            if (used + width > columns) break;
            result.appendCodePoint(cp);
            used += width;
            column += width;
            visibleBase = true;
        }
        return result.toString();
    }
    private static String number(double value) { return String.format(Locale.ROOT, "%.6g", value); }
}
