package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.RunSnapshot;
import io.github.pho001.synaptik.trace.TraceStatistics;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.concurrent.CompletableFuture;

/** Controllable owner boundary for presentation tests; never opens files, sources or native runtimes. */
final class FakeRunSession implements RunSession {
    record Save(char kind, Path destination, List<Path> guards, CompletableFuture<Path> result) {}
    final List<String> commands = new java.util.concurrent.CopyOnWriteArrayList<>();
    final List<Save> saves = new java.util.concurrent.CopyOnWriteArrayList<>();
    final List<String> details = new ArrayList<>(List.of("Detached run summary"));
    volatile boolean ready;
    volatile boolean done;
    boolean finishOnStop;
    RuntimeException startFailure;
    int code;
    volatile ArtifactInspection inspection;
    volatile PredictionProgress prediction;
    volatile io.github.pho001.synaptik.execution.run.RunCheckpoint completedCheckpoint;
    @Override public io.github.pho001.synaptik.execution.run.RunCheckpoint completedCheckpoint() { return done ? completedCheckpoint : null; }
    @Override public void releaseCompletedCheckpoint() { completedCheckpoint = null; }
    volatile List<RunExport> automaticExports = List.of();
    volatile RunSnapshot snapshot = new io.github.pho001.synaptik.execution.run.RunSnapshot(RunPhase.PAUSED, RunOptions.epochs(1), 0, 0, 1, 1,
            new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0), Optional.empty());

    @Override public void start() {
        commands.add("start");
        if (startFailure != null) throw startFailure;
    }
    @Override public boolean done() { return done; }
    @Override public int exitCode() { return code; }
    @Override public String status() { return done ? "Completed" : ready ? "Ready" : "Running"; }
    @Override public List<String> details() { return details; }
    @Override public List<TraceStatistics.PhaseStats> trace() { return List.of(); }
    @Override public boolean ready() { return ready; }
    @Override public ArtifactInspection inspection() { return inspection; }
    @Override public PredictionProgress prediction() { return prediction; }
    @Override public List<RunExport> automaticExports() { return automaticExports; }
    @Override public RunSnapshot snapshot() { return snapshot; }
    @Override public void confirmStart() { commands.add("confirm"); ready = false; }
    @Override public void pause() { commands.add("pause"); }
    @Override public void resume() { commands.add("resume"); }
    @Override public void stop() { commands.add("stop"); if (finishOnStop) done = true; }
    @Override public CompletableFuture<StateSlice> readState(String name, long offset, int count) {
        commands.add("read");
        return CompletableFuture.failedFuture(new IllegalStateException("No test state available"));
    }
    @Override public CompletableFuture<Path> save(char kind, Path destination, List<Path> otherTargets) {
        commands.add("save " + kind);
        var result = new CompletableFuture<Path>();
        saves.add(new Save(kind, destination, List.copyOf(otherTargets), result));
        return result;
    }
    @Override public void awaitCleanup() { commands.add("cleanup"); }
}
