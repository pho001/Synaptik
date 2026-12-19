package io.github.pho001.synaptik.execution;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.NotLinkException;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.HashSet;

/**
 * Filesystem identity checks shared by applications and artifact/run export admission.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pathIdentity"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class ArtifactPaths {
    private ArtifactPaths() {}

    /**
     * Tests whether paths refer to the same file or prospective destination without creating files.
     * Resolves hard links, symbolic links and existing ancestor aliases, even if destination parents
     * do not yet exist. Case-only destinations follow the actual filesystem's case sensitivity.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pathIdentity"}
     *
     * @param first first filesystem target whose aliases should be compared
     * @param second second filesystem target whose aliases should be compared
     * @return whether both paths identify the same target
     * @throws IOException if identity cannot be established, including ambiguous case sensitivity
     */
    public static boolean sameTarget(Path first, Path second) throws IOException {
        if (first.toAbsolutePath().equals(second.toAbsolutePath())) return true;
        try {
            if (Files.isSameFile(first, second)) return true;
        } catch (NoSuchFileException missing) {
            // Resolve the longest existing prefix instead of creating probe files or directories.
        }
        var left = resolve(first);
        var right = resolve(second);
        if (left.path().equals(right.path())) return true;
        if (!Files.isSameFile(left.parent(), right.parent())) return false;
        if (left.suffix().equals(right.suffix())) return true;
        if (!left.suffix().equalsIgnoreCase(right.suffix())) return false;
        if (!Files.isDirectory(left.parent())) return false;
        return caseInsensitive(left.parent());
    }

    /**
     * Compares the directory entries that atomic replacement would publish, without following
     * an alias at the final path component. Distinct hard links remain distinct destinations.
     * @param first prospective file with an existing parent directory
     * @param second prospective file with an existing parent directory
     * @return whether the paths name the same publication entry under the actual filesystem case rules
     * @throws IOException if a parent cannot be resolved or case rules cannot be established
     */
    public static boolean samePublicationPath(Path first, Path second) throws IOException {
        var left = first.toAbsolutePath();
        var right = second.toAbsolutePath();
        if (left.equals(right)) return true;
        String leftName = left.getFileName().toString();
        String rightName = right.getFileName().toString();
        if (!leftName.equalsIgnoreCase(rightName)) return false;
        var parent = left.getParent().toRealPath();
        if (!Files.isSameFile(parent, right.getParent())) return false;
        return leftName.equals(rightName) || caseInsensitive(parent);
    }

    /**
     * Checks whether replacing a directory entry changes the file read via the opening path.
     * Symbolic links follow replacements at each hop. A separate hard link keeps its original bytes.
     * @param opening path whose subsequent reads matter
     * @param destination directory entry to replace atomically
     * @return true if the destination is on the path, false for an unrelated or unresolved chain
     * @throws IOException if a link or the filesystem case rules cannot be read
     */
    public static boolean followsPublication(Path opening, Path destination) throws IOException {
        HashSet<Path> visited = null;
        while (true) {
            Path parent = opening.toAbsolutePath().getParent();
            if (parent == null || !Files.isDirectory(parent)) return false;
            if (samePublicationPath(opening, destination)) return true;
            if (!Files.isSymbolicLink(opening)) return false;
            if (visited == null) visited = new HashSet<>();
            if (!visited.add(opening) || visited.size() > 40) return false;
            opening = opening.resolveSibling(Files.readSymbolicLink(opening));
        }
    }

    private record Resolved(Path parent, String suffix) {
        Path path() { return parent.resolve(suffix).normalize(); }
    }

    private static Resolved resolve(Path path) throws IOException {
        Path current = path.toAbsolutePath();
        var suffix = new ArrayDeque<String>();
        int followedLinks = 0;
        for (;;) {
            try {
                return new Resolved(current.toRealPath(), String.join(current.getFileSystem().getSeparator(), suffix));
            } catch (NoSuchFileException missing) {
                if (current.getParent() == null) throw missing;
                try {
                    var link = Files.readSymbolicLink(current);
                    if (++followedLinks > 40) throw new IOException("Cannot resolve symbolic-link chain: " + path);
                    current = current.resolveSibling(link);
                } catch (NoSuchFileException | NotLinkException absent) {
                    suffix.addFirst(current.getFileName().toString());
                    current = current.getParent();
                }
            }
        }
    }

    /** Infer sensitivity from real directory entries, never from the OS name or a mutating probe. */
    private static boolean caseInsensitive(Path directory) throws IOException {
        var store = Files.getFileStore(directory);
        for (Path current = directory; current != null && Files.getFileStore(current).equals(store); current = current.getParent()) {
            var names = new HashSet<String>();
            try (var entries = Files.newDirectoryStream(current)) {
                for (Path entry : entries) names.add(entry.getFileName().toString());
            }
            for (String name : names) {
                if (!Files.exists(current.resolve(name))) continue;
                String alternate = alternateCase(name);
                if (alternate.equals(name) || names.contains(alternate)) continue;
                try {
                    return Files.isSameFile(current.resolve(name), current.resolve(alternate));
                } catch (NoSuchFileException missing) {
                    return false;
                }
            }
        }
        // Ambiguous case-only destinations are unsafe when no read-only witness is available.
        throw new IOException("Cannot determine filesystem case sensitivity for " + directory);
    }

    private static String alternateCase(String name) {
        for (int i = 0; i < name.length(); i++) {
            char character = name.charAt(i);
            if (character >= 'a' && character <= 'z' || character >= 'A' && character <= 'Z') {
                char replacement = character >= 'a' && character <= 'z'
                        ? (char) (character - ('a' - 'A')) : (char) (character + ('a' - 'A'));
                return name.substring(0, i) + replacement + name.substring(i + 1);
            }
        }
        return name;
    }
}
