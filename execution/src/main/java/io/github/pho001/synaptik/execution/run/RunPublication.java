package io.github.pho001.synaptik.execution.run;

import java.nio.file.Path;
import java.util.Objects;
import java.util.Optional;

/**
 * Document origin and publication guards carried by one detached checkpoint.
 * A pending save with no token still needs to be written.
 */
public record RunPublication(Optional<Path> directory, boolean requiresDirectory, Optional<OpenedDocument> opening,
                             Optional<PendingBestSave> pendingBestSave, boolean publishedBest,
                             Optional<String> bestDestinationVersion) {
    public RunPublication {
        directory = directory.map(path -> path.toAbsolutePath().normalize());
        Objects.requireNonNull(opening, "opening");
        Objects.requireNonNull(pendingBestSave, "pendingBestSave");
        Objects.requireNonNull(bestDestinationVersion, "bestDestinationVersion");
        if (requiresDirectory && directory.isPresent())
            throw new IllegalArgumentException("A checkpoint with a known origin does not require a directory");
        if (publishedBest && pendingBestSave.isPresent())
            throw new IllegalArgumentException("A published best cannot also have a pending publication");
        if (bestDestinationVersion.isPresent() && (pendingBestSave.isPresent()
                || !bestDestinationVersion.orElseThrow().matches("[0-9a-f]{64}")))
            throw new IllegalArgumentException("Invalid best-checkpoint destination version");
    }

    /** {@return publication state for a run with no associated files} */
    public static RunPublication empty() {
        return new RunPublication(Optional.empty(), false, Optional.empty(), Optional.empty(), false, Optional.empty());
    }

    /** Opening path, whole-document token and best destination if it aliased the input at load time. */
    public record OpenedDocument(Path path, String version, Optional<Path> bestAlias) {
        public OpenedDocument {
            path = path.toAbsolutePath();
            Objects.requireNonNull(version, "version");
            Objects.requireNonNull(bestAlias, "bestAlias");
        }
    }

    /** An unpublished best, optionally conditional on a complete artifact document version. */
    public record PendingBestSave(Optional<String> expectedVersion) {
        public PendingBestSave {
            Objects.requireNonNull(expectedVersion, "expectedVersion");
            if (expectedVersion.isPresent() && !expectedVersion.orElseThrow().matches("[0-9a-f]{64}")) {
                throw new IllegalArgumentException("Invalid best-checkpoint document version");
            }
        }
    }

    /** {@return the explicit guard for the best destination, including any pending write} */
    public Optional<String> expectedBestVersion() {
        return bestDestinationVersion.or(() -> pendingBestSave.flatMap(PendingBestSave::expectedVersion));
    }

    RunPublication atOrigin(Optional<Path> origin, Optional<OpenedDocument> opened) {
        if (directory.equals(origin) && opening.equals(opened)) return this;
        return new RunPublication(origin, requiresDirectory && origin.isEmpty(), opened, pendingBestSave,
                publishedBest, bestDestinationVersion);
    }

    RunPublication retarget(boolean hasTarget) {
        var pending = hasTarget ? pendingBestSave.map(ignored -> new PendingBestSave(Optional.empty())) : Optional.<PendingBestSave>empty();
        return new RunPublication(directory, requiresDirectory, opening, pending, false, Optional.empty());
    }

    RunPublication withBestVersion(Optional<String> token) {
        return new RunPublication(directory, requiresDirectory, opening,
                pendingBestSave.map(ignored -> new PendingBestSave(token)), publishedBest,
                pendingBestSave.isEmpty() ? token : Optional.empty());
    }

    RunPublication asPublishedBest() {
        return new RunPublication(directory, requiresDirectory, opening, Optional.empty(), true, Optional.empty());
    }

    RunPublication requiringDirectory() {
        return requiresDirectory ? this : new RunPublication(directory, true, opening, pendingBestSave,
                publishedBest, bestDestinationVersion);
    }
}
