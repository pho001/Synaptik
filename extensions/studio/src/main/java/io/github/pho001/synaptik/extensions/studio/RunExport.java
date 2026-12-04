package io.github.pho001.synaptik.extensions.studio;

import java.nio.file.Path;
import java.util.Objects;

/** Presentation receipt; a requested export is pending until the owner confirms it. */
record RunExport(long id, char kind, Path destination, Status status, String message) {
    enum Status { PENDING, SAVED, FAILED }
    RunExport {
        Objects.requireNonNull(destination); Objects.requireNonNull(status); Objects.requireNonNull(message);
        RunController.exportName(kind);
    }
    RunExport complete(Path path) { return new RunExport(id, kind, path, Status.SAVED, "Owner confirmed the file was saved"); }
    RunExport fail(Throwable failure) { return new RunExport(id, kind, destination, Status.FAILED, TuiView.diagnostic(failure)); }
}
