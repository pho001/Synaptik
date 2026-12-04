package io.github.pho001.synaptik.xla.internal;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Properties;

import static org.junit.jupiter.api.Assertions.*;

class PjrtMetalLibraryTest {
    private static final byte[] CONTENT = "abc".getBytes(StandardCharsets.US_ASCII);
    private static final String DIGEST = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    @Test
    void rejectsUnsupportedHostsAndUnknownOrOldMacosVersionsBeforeNativeLoading() {
        assertThrows(LinkageError.class, () -> PjrtMetalLibrary.requireSupportedHost("Linux", "aarch64", "26.0"));
        assertThrows(LinkageError.class, () -> PjrtMetalLibrary.requireSupportedHost("Mac OS X", "x86_64", "26.0"));
        assertThrows(LinkageError.class, () -> PjrtMetalLibrary.requireSupportedHost("Mac OS X", "aarch64", "15.7.2"));
        assertThrows(LinkageError.class, () -> PjrtMetalLibrary.requireSupportedHost("Mac OS X", "arm64", "unknown"));
        assertDoesNotThrow(() -> PjrtMetalLibrary.requireSupportedHost("Mac OS X", "aarch64", "26.0"));
        assertDoesNotThrow(() -> PjrtMetalLibrary.requireSupportedHost("Mac OS X", "arm64", "27.1"));
    }

    @Test
    void exposesOnlyVerifiedBytesAndRejectsCorruptPayloadsBeforeDlopen() throws Exception {
        var file = PjrtMetalLibrary.extractVerified(new ByteArrayInputStream(CONTENT), DIGEST);
        try {
            assertArrayEquals(CONTENT, Files.readAllBytes(file));
            assertEquals("pjrt_c_api_mtl_plugin.dylib", file.getFileName().toString());
            assertFalse(Files.exists(file.resolveSibling(file.getFileName() + ".part")));
        } finally {
            Files.deleteIfExists(file);
            Files.deleteIfExists(file.getParent());
        }
        var failure = assertThrows(LinkageError.class, () -> PjrtMetalLibrary.extractVerified(
                new ByteArrayInputStream("abd".getBytes(StandardCharsets.US_ASCII)), DIGEST));
        assertTrue(failure.getMessage().contains("checksum mismatch"));
        assertThrows(LinkageError.class, () -> PjrtMetalLibrary.extractVerified(new ByteArrayInputStream(CONTENT), ""));
        assertThrows(LinkageError.class, () -> PjrtMetalLibrary.extractVerified(new ByteArrayInputStream(CONTENT), null));
    }

    @Test
    void rejectsChangedArtifactIdentityAbiAndLibraryMetadata() throws Exception {
        var lock = new Properties();
        try (var input = getClass().getResourceAsStream("/io/github/pho001/synaptik/xla/internal/native/graft-metal.properties")) {
            assertNotNull(input);
            lock.load(input);
        }
        for (String key : new String[]{"artifact.identity", "publisher.commit", "macos-arm64.library",
                "minimum.macos", "pjrt.api.minor", "pjrt.api.struct_size", "library.sha256"}) {
            var changed = new Properties();
            changed.putAll(lock);
            changed.setProperty(key, key.equals("macos-arm64.library") ? "../untrusted.dylib" : "invalid");
            assertThrows(LinkageError.class, () -> PjrtMetalLibrary.validateMetadata(changed), key);
        }
        var missing = new Properties();
        missing.putAll(lock);
        missing.remove("library.sha256");
        assertThrows(LinkageError.class, () -> PjrtMetalLibrary.validateMetadata(missing));
    }
}
