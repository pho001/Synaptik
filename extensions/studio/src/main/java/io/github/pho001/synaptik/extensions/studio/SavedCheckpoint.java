package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.ArtifactPaths;
import java.io.IOException;
import java.nio.file.Path;

/** Saves a confirmed on-disk checkpoint after training has released its native resources. */
final class SavedCheckpoint {
    private SavedCheckpoint() {}

    static Path promptCopy(TuiConsole console, RunWorkspace workspace) throws IOException {
        Path source = workspace.savedSnapshot();
        if (workspace.prediction() || !workspace.view().done() || source == null)
            throw new IllegalStateException("No saved training snapshot is available. Save during training or configure an end-of-run checkpoint.");
        String name = source.getFileName().toString();
        int dot = name.lastIndexOf('.');
        Path initial = source.resolveSibling((dot > 0 ? name.substring(0, dot) : name) + "-copy.synmodel");
        if (Experiment.find(source) != null && workspace.view().snapshot() != null) {
            var snapshot = workspace.view().snapshot();
            long epochs = snapshot.metrics().lastEpoch().map(epoch -> epoch.epoch() + 1).orElse(snapshot.epoch());
            initial = SnapshotFiles.suggest(source.getParent(), epochs);
        }
        String value = TuiScreens.prompt(console, "Save snapshot copy from " + source, initial.toString(), true);
        if (value == null) return null;
        if (value.isBlank()) throw new IllegalArgumentException("Choose an output file");
        Path destination = Path.of(value);
        return TuiScreens.commit(console, "Save snapshot copy", () -> copy(workspace.options(), source, destination));
    }

    static Path copy(CliOptions options, Path source, Path destination) throws IOException {
        source = Experiment.open(source);
        for (Path protectedPath : new Path[]{source, options.modelOrRun(), options.saveModel(), options.saveInference()})
            if (protectedPath != null && ArtifactPaths.sameTarget(protectedPath, destination))
                throw new IllegalArgumentException("Snapshot copy would overwrite an existing run artifact: " + protectedPath);
        return ArtifactInspection.load(null, source).saveAs(options.withArtifact(null, source), 'w', destination);
    }
}
