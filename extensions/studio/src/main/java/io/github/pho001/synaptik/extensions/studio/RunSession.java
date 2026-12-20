package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.execution.run.RunSnapshot;
import io.github.pho001.synaptik.trace.TraceStatistics;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/**
 * UI-facing run boundary. Replies contain detached values; commands do not transfer
 * ownership of the runner, source cursor or native resources to the terminal thread.
 */
interface RunSession {
    @FunctionalInterface interface Factory {
        RunSession create(CliOptions options, boolean confirmBeforeStart);
    }

    void start();
    boolean done();
    int exitCode();
    String status();
    List<String> details();
    List<TraceStatistics.PhaseStats> trace();
    boolean ready();
    default CliOptions admittedOptions() { return null; }
    ArtifactInspection inspection();
    RunSnapshot snapshot();
    default PredictionProgress prediction() { return null; }
    default List<RunExport> automaticExports() { return List.of(); }
    default io.github.pho001.synaptik.execution.run.RunCheckpoint completedCheckpoint() { return null; }
    default void releaseCompletedCheckpoint() {}
    default java.util.Map<String, String> optimizationProfile() { return java.util.Map.of(); }
    default String optimizationStatus() { return "Waiting for confirmed start"; }
    void confirmStart();
    void pause();
    void resume();
    void stop();
    CompletableFuture<StateSlice> readState(String name, long offset, int count);
    CompletableFuture<Path> save(char kind, Path destination, List<Path> otherTargets);
    void awaitCleanup();
}
