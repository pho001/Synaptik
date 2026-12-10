package io.github.pho001.synaptik.extensions.workbench.io;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

public final class AtomicFiles {
    private AtomicFiles() {}

    @FunctionalInterface
    public interface Write { void to(Path temporary) throws IOException; }

    public static void replace(Path path, Write write) throws IOException { publish(path, true, write); }

    public static void publish(Path path, boolean replace, Write write) throws IOException {
        var temp = Files.createTempFile(path.toAbsolutePath().getParent(), ".workbench-", ".tmp");
        try {
            write.to(temp);
            if (replace) {
                Files.move(temp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } else {
                // Publish the completed file only if the destination name is still free.
                try { Files.createLink(path, temp); }
                catch (UnsupportedOperationException unsupported) {
                    throw new IOException("Atomic creation requires hard-link support at " + path, unsupported);
                }
            }
        } finally {
            Files.deleteIfExists(temp);
        }
    }
}
