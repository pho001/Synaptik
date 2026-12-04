package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.RunSnapshot;
import io.github.pho001.synaptik.execution.run.RunTrace;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/** Run presentation state and commands. No terminal reads, rendering, dialogs or native execution. */
final class RunController {
    record View(RunSnapshot snapshot, List<RunTrace.PhaseStats> trace, String status,
                List<String> details, boolean ready, boolean done, String notice, int pendingExports,
                PredictionProgress prediction, List<RunExport> exports, List<RunExport> automaticExports, int exitCode) {
        View {
            trace = List.copyOf(trace); details = List.copyOf(details);
            exports = List.copyOf(exports); automaticExports = List.copyOf(automaticExports);
        }
        View withSnapshotCopy(Path source, Path destination) {
            if (!done) throw new IllegalStateException("Stored snapshot copies require a finished run");
            var copies = new ArrayList<>(exports);
            long id = copies.stream().mapToLong(RunExport::id).max().orElse(0) + 1;
            if (copies.size() >= 64) copies.removeFirst();
            copies.add(new RunExport(id, 'w', destination, RunExport.Status.SAVED, "Copy of saved snapshot: " + source));
            return new View(snapshot, trace, status, details, ready, done, "Saved snapshot copy: " + destination,
                    pendingExports, prediction, copies, automaticExports, exitCode);
        }
    }
    private record PendingSave(long id, char kind, Path path, CompletableFuture<Path> result) {}

    private final RunSession run;
    private final List<PendingSave> saves = new ArrayList<>();
    private final List<RunExport> exports = new ArrayList<>();
    private final boolean training;
    private long exportId;
    private String notice = "Enter starts after preflight; F4 actions also work inside model inspection and diagrams";
    private boolean leaving;
    private boolean interrupted;
    private boolean stopAfterSaves;

    RunController(RunSession run) { this(run, true); }
    RunController(RunSession run, boolean training) {
        this.run = java.util.Objects.requireNonNull(run, "run"); this.training = training;
        if (!training) notice = "Prediction runs on its worker; s stops, output is available after successful completion";
    }
    View view() {
        return new View(run.snapshot(), run.trace(), run.status(), run.details(), run.ready(), run.done(), notice, saves.size(),
                run.prediction(), exports, run.automaticExports(), exitCode());
    }
    boolean leaving() { return leaving; }
    boolean stoppingAfterSaves() { return stopAfterSaves; }
    boolean finished() { return leaving && run.done(); }
    int exitCode() { return interrupted ? 130 : run.exitCode(); }
    void notice(String value) { notice = value; }
    void snapshotCopied(Path source, Path destination) {
        if (!training) throw new IllegalStateException("Prediction has no training snapshots");
        var updated = view().withSnapshotCopy(source, destination);
        exports.clear(); exports.addAll(updated.exports());
        exportId = exports.getLast().id(); notice = updated.notice();
    }

    /** Called on the UI thread; a failed export cancels an ordinary leave request. */
    void refresh() {
        boolean failed = false;
        String failureNotice = null;
        for (var iterator = saves.iterator(); iterator.hasNext();) {
            var save = iterator.next();
            if (!save.result().isDone()) continue;
            try {
                Path path = save.result().join();
                updateExport(save.id(), path, null);
                notice = "Saved " + exportName(save.kind()) + ": " + path;
            }
            catch (RuntimeException failure) {
                updateExport(save.id(), null, failure);
                notice = "Save failed; remaining in TUI: " + TuiView.diagnostic(failure);
                failureNotice = notice;
                stopAfterSaves = false;
                failed = true;
            }
            iterator.remove();
        }
        if (failed && !interrupted) leaving = false;
        if (failureNotice != null) notice = failureNotice;
        if (stopAfterSaves && saves.isEmpty()) {
            run.stop();
            stopAfterSaves = false;
            notice = "Stop requested at a safe boundary; waiting for owner cleanup";
        }
    }

    void confirmStart() {
        if (!training) { notice = "Prediction starts from its submitted setup"; return; }
        if (run.ready()) {
            run.confirmStart();
            notice = "Start confirmed; native compilation runs on the owner";
        } else notice = run.done() ? "Owner closed; load a stored artifact to start another run"
                : "Waiting for preflight, or the current run has already started";
    }
    void pause() {
        if (!training) notice = "Prediction supports cooperative stop; pause is a training control";
        else if (run.done()) notice = "Owner closed; Resume a saved run is a separate workflow";
        else { run.pause(); notice = "Pause requested for the current run (safe batch boundary)"; }
    }
    void resume() {
        if (!training) notice = "Prediction has no training checkpoint or pause state";
        else if (run.done()) notice = "Owner closed; Resume a saved run is a separate workflow";
        else { run.resume(); notice = "Continue requested for the current run; no saved checkpoint was loaded"; }
    }
    void stop() {
        if (run.done()) notice = "Current owner is already closed: " + run.status();
        else {
            stopAfterSaves = !saves.isEmpty() && !run.ready();
            if (!stopAfterSaves) run.stop();
            notice = stopAfterSaves ? "Waiting for pending exports before stopping"
                    : "Stop requested at a safe boundary; waiting for owner cleanup";
        }
    }
    void cancelBeforeStart() {
        leaving = true;
        run.stop();
        notice = "Cancelling before native compilation";
    }
    void leaveAfterSaves() {
        leaving = true;
        stopAfterSaves = true;
        notice = saves.isEmpty() ? "Stopping at the next safe boundary" : "Waiting for confirmed exports before stopping";
    }
    void interrupt() {
        interrupted = true;
        leaving = true;
        run.stop();
        notice = "Interrupted; waiting for owner cleanup (queued exports may be rejected)";
    }
    void endOfInput() {
        leaving = true;
        run.stop();
        notice = "Input closed; waiting for owner cleanup";
    }

    boolean canSave() {
        if (!training) notice = "Prediction writes its configured output file; training exports are unavailable";
        else if (run.done()) notice = "Owner closed; open a saved artifact for stored save-as";
        else if (run.snapshot() == null || run.ready()) notice = "Save becomes available after native training initialization";
        else if (saves.size() >= 32) notice = "Export queue is full";
        else return true;
        return false;
    }
    boolean save(char kind, Path destination) {
        String name = exportName(kind);
        if (!canSave()) return false;
        (kind == 'w' ? StudioArtifact.TRAINING_SNAPSHOT : StudioArtifact.MODEL_FILE).requireName(destination);
        List<Path> guarded = saves.stream().filter(save -> save.kind() != kind && !save.result().isDone())
                .map(PendingSave::path).toList();
        var result = run.save(kind, destination, guarded);
        long id = ++exportId;
        if (exports.size() >= 64) {
            for (int i = 0; i < exports.size(); i++) if (exports.get(i).status() != RunExport.Status.PENDING) { exports.remove(i); break; }
        }
        exports.add(new RunExport(id, kind, destination, RunExport.Status.PENDING, "Waiting for owner confirmation"));
        saves.add(new PendingSave(id, kind, destination, result));
        notice = "Requested " + name + ": " + destination;
        return true;
    }
    private void updateExport(long id, Path path, Throwable failure) {
        for (int i = 0; i < exports.size(); i++) if (exports.get(i).id() == id) {
            var before = exports.get(i);
            exports.set(i, failure == null ? before.complete(path) : before.fail(failure));
            return;
        }
    }
    static String exportName(char kind) {
        return switch (kind) {
            case 'w' -> "training snapshot";
            case 'm' -> "model file";
            case 'i' -> "inference export";
            default -> throw new IllegalArgumentException("Unknown export kind");
        };
    }
}
