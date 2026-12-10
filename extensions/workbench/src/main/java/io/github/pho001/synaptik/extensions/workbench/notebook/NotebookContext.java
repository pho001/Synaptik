package io.github.pho001.synaptik.extensions.workbench.notebook;

import java.nio.file.Path;

/** File resolution for the active notebook cell or console command. */
public final class NotebookContext {
    static final ScopedValue<Path> DIRECTORY = ScopedValue.newInstance();
    private NotebookContext() {}

    public static Path directory() {
        return DIRECTORY.isBound() ? DIRECTORY.get() : Path.of("").toAbsolutePath();
    }
}
