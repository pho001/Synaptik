package io.github.pho001.synaptik.artifact;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static java.nio.file.StandardCopyOption.ATOMIC_MOVE;
import static java.nio.file.StandardCopyOption.REPLACE_EXISTING;
import static org.junit.jupiter.api.Assertions.*;

class ArtifactPathsTest {
    @TempDir Path directory;

    @Test void onlySymbolicLinksFollowAnAtomicReplacement() throws IOException {
        var target = Files.writeString(directory.resolve("model"), "before");
        var hard = Files.createLink(directory.resolve("hard"), target);
        var link = Files.createSymbolicLink(directory.resolve("link"), target.getFileName());
        var chain = Files.createSymbolicLink(directory.resolve("chain"), link.getFileName());
        assertTrue(ArtifactPaths.sameTarget(hard, target));
        assertFalse(ArtifactPaths.samePublicationPath(hard, target));
        assertFalse(ArtifactPaths.followsPublication(hard, target));
        assertTrue(ArtifactPaths.followsPublication(chain, target));

        Files.move(Files.writeString(directory.resolve("replacement"), "after"), target, ATOMIC_MOVE, REPLACE_EXISTING);
        assertEquals("before", Files.readString(hard));
        assertEquals("after", Files.readString(chain));
        assertFalse(ArtifactPaths.sameTarget(hard, target));
    }

    @Test void prospectivePathsFollowLinksAndTheActualFileSystemCaseRules() throws IOException {
        var witness = Files.createFile(directory.resolve("witness"));
        var alias = Files.createSymbolicLink(directory.resolve("alias"), directory);
        var missing = directory.resolve("missing/model");
        assertTrue(ArtifactPaths.sameTarget(alias.resolve("missing/model"), missing));
        assertEquals(Files.exists(directory.resolve("WITNESS")),
                ArtifactPaths.sameTarget(missing, alias.resolve("missing/MODEL")));
        assertFalse(Files.exists(missing.getParent()));

        var broken = Files.createSymbolicLink(directory.resolve("broken"), Path.of("missing"));
        assertFalse(ArtifactPaths.followsPublication(broken, witness));
        Files.createSymbolicLink(directory.resolve("a"), Path.of("b"));
        Files.createSymbolicLink(directory.resolve("b"), Path.of("a"));
        assertFalse(ArtifactPaths.followsPublication(directory.resolve("a"), witness));
    }
}
