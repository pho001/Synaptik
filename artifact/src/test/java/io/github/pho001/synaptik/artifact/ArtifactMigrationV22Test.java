package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.nn.model.Model;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class ArtifactMigrationV22Test {
    // Archived source-free V22 release of the Workbench Tone classifier.
    private static final String TONE = "tone-classifier-v22.synmodel";
    // Written by V22 Artifacts.writeTo: the seeded (42) scalar-feature Linear model "probe",
    // with an explicit checkpoint (1.25f weight, -0.0f bias) and opaque run bytes.
    private static final String AUTHORED = "authored-run-v22.synmodel";
    private static final ArtifactLimits LIMITS = ArtifactLimits.defaults();
    private static final int INFERENCE_RECEIPT_OFFSET = Long.BYTES + Integer.BYTES + Byte.BYTES;
    private static final int SHA256_BYTES = 32;

    @TempDir Path directory;

    @Test void importsTwoConsecutiveV22BlocksWithoutConsumingTheSibling() throws IOException {
        byte[] tone = fixture(TONE);
        byte[] authored = fixture(AUTHORED);
        var source = new ByteArrayInputStream(ByteBuffer.allocate(tone.length + authored.length)
                .put(tone).put(authored).array());

        var structural = ArtifactMigration.readFrom(source, tone.length, LIMITS);
        assertTrue(structural.program().source().isEmpty());
        var structure = structural.program().structure().orElseThrow();
        assertEquals(List.of("Linear", "Tanh", "Linear"), structure.children().stream()
                .map(child -> child.layer().kind()).toList());
        assertEquals(12L, structure.layer().inputs().getFirst().shape().dimension(1).staticSize().orElseThrow());
        assertEquals(2L, structure.layer().outputs().getFirst().shape().dimension(1).staticSize().orElseThrow());
        assertEquals(0x3e5c5310, structural.state().data("layers/0/weight").get(ValueLayout.JAVA_INT_UNALIGNED, 0));

        var streamed = ArtifactMigration.readFrom(source, authored.length, LIMITS);
        assertAuthoredContent(streamed);
        var run = streamed.runSection().orElseThrow();
        assertTrue(run.directory().isEmpty());
        var destination = directory.resolve("streamed.synmodel");
        var missingBase = assertThrows(IOException.class, () -> Artifacts.save(destination, streamed));
        assertTrue(missingBase.getMessage().contains("Associate a directory"), missingBase::getMessage);
        assertFalse(Files.exists(destination));
    }

    @Test void loadsV22WithTheOriginalDirectoryAndRefusesPublicationElsewhere() throws IOException {
        var original = Files.createDirectory(directory.resolve("original"));
        Files.write(original.resolve(AUTHORED), fixture(AUTHORED));
        var alias = Files.createSymbolicLink(directory.resolve("alias"), original);
        var artifact = ArtifactMigration.load(alias.resolve(AUTHORED));
        assertAuthoredContent(artifact);
        assertEquals(original.toRealPath(), artifact.runSection().orElseThrow().directory().orElseThrow());

        var destination = Files.createDirectory(directory.resolve("elsewhere")).resolve(AUTHORED);
        var mismatch = assertThrows(IOException.class, () -> Artifacts.save(destination, artifact));
        assertTrue(mismatch.getMessage().contains("Rebase the run section"), mismatch::getMessage);
        assertFalse(Files.exists(destination));
    }

    @Test void openingRetainsTheOriginalTokenEvenIfTheHistoricalPathIsReplaced() throws IOException {
        var historical = Files.write(directory.resolve("historical.synmodel"), fixture(AUTHORED));
        var opened = ArtifactMigration.open(historical, LIMITS);
        assertAuthoredContent(opened.artifact());
        assertEquals(Artifacts.versionToken(historical), opened.version());
        assertEquals(directory.toRealPath(), opened.artifact().runSection().orElseThrow().directory().orElseThrow());

        var replacement = directory.resolve(TONE);
        byte[] other = fixture(TONE);
        Files.write(replacement, other);
        Files.move(replacement, historical, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        var refused = assertThrows(IOException.class,
                () -> Artifacts.replace(historical, opened.version(), opened.artifact()));
        assertTrue(refused.getMessage().contains("changed on disk"), refused::getMessage);
        assertArrayEquals(other, Files.readAllBytes(historical));
    }

    @Test void neverReplacesAnExistingMigrationDestinationEvenWhenItIsADanglingLink() throws IOException {
        byte[] original = fixture(TONE);
        var source = Files.write(directory.resolve(TONE), original);
        byte[] previous = fixture(AUTHORED);
        var destination = Files.write(directory.resolve("destination.synmodel"), previous);
        var absent = directory.resolve("absent.synmodel");
        var link = Files.createSymbolicLink(directory.resolve("linked.synmodel"), absent);
        for (var reserved : List.of(destination, link)) {
            var refusal = assertThrows(IOException.class, () -> ArtifactMigration.migrate(source, reserved));
            assertTrue(refusal.getMessage().contains("changed on disk"), refusal::getMessage);
        }
        assertFalse(Files.exists(absent));
        assertEquals(absent, Files.readSymbolicLink(link));
        assertArrayEquals(previous, Files.readAllBytes(destination));
        assertArrayEquals(original, Files.readAllBytes(source));
    }

    @Test void refusesToConvertV22WithAContinuationInTheModelOnlyConverter() throws IOException {
        byte[] original = fixture(AUTHORED);
        var source = Files.write(directory.resolve(AUTHORED), original);
        var destination = directory.resolve("elsewhere.synmodel");
        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.migrate(source, destination));
        assertTrue(refusal.getMessage().contains("RunMigration.migrateModel"), refusal::getMessage);
        assertFalse(Files.exists(destination));
        assertArrayEquals(original, Files.readAllBytes(source));
    }

    @Test void copiesAlreadyAuthoredAndCapturedV22WithoutChangingTheProgramOrState() throws IOException {
        var bytes = fixture(AUTHORED);
        var authored = ArtifactMigration.readFrom(new ByteArrayInputStream(bytes), bytes.length, LIMITS).withoutRunSection();
        var capturedPath = directory.resolve("captured-v1.synmodel");
        try (var resource = getClass().getResourceAsStream("/legacy/model-v1.synmodel")) {
            assertNotNull(resource);
            Files.copy(resource, capturedPath);
        }
        var captured = ArtifactMigration.load(capturedPath);
        for (var artifact : List.of(authored, captured)) {
            var source = directory.resolve("standalone.synmodel");
            var destination = directory.resolve("converted.synmodel");
            Artifacts.save(source, artifact);
            ArtifactMigration.migrate(source, destination);
            var copied = Artifacts.load(destination);
            assertEquals(artifact.program(), copied.program());
            assertEquals(artifact.storedValues(), copied.storedValues());
            assertEquals(artifact.state().schema(), copied.state().schema());
            for (var entry : artifact.state().schema().entries())
                assertEquals(-1L, artifact.state().data(entry.name()).mismatch(copied.state().data(entry.name())), entry.name());
            Files.delete(destination);
        }
    }

    @Test void enforcesV22ChecksumSourceOriginAndSectionBoundsOnBothEntryPoints() throws Exception {
        byte[] original = fixture(AUTHORED);
        byte[] badChecksum = original.clone();
        badChecksum[badChecksum.length - 1] ^= 1;
        assertRejected(badChecksum, "checksum mismatch");

        byte[] badReceipt = original.clone();
        badReceipt[INFERENCE_RECEIPT_OFFSET] ^= 1;
        assertRejected(resign(badReceipt), "inference phase origin");

        byte[] badSourceExtent = original.clone();
        // An authored V22 block has inference, training and evaluation receipt slots before the source extent.
        ByteBuffer.wrap(badSourceExtent).putLong(INFERENCE_RECEIPT_OFFSET + 3 * SHA256_BYTES, Long.MAX_VALUE);
        assertRejected(resign(badSourceExtent), "section extent");
    }

    private static byte[] fixture(String name) throws IOException {
        try (var resource = ArtifactMigrationV22Test.class.getResourceAsStream("/legacy/" + name)) {
            assertNotNull(resource, name);
            byte[] bytes = resource.readAllBytes();
            assertEquals(22, ByteBuffer.wrap(bytes).getInt(Long.BYTES), name);
            return bytes;
        }
    }

    private static void assertAuthoredContent(ModelArtifact artifact) {
        var structure = artifact.program().source().map(Model.Source::structure).orElseThrow();
        assertEquals("probe", structure.children().getFirst().layer().name());
        assertEquals(0x3fa00000, artifact.state().data("probe/weight").get(ValueLayout.JAVA_INT_UNALIGNED, 0));
        assertEquals(0x80000000, artifact.state().data("probe/bias").get(ValueLayout.JAVA_INT_UNALIGNED, 0));
        assertArrayEquals(new byte[] {1, 7, (byte) 0xff, 3}, artifact.runSection().orElseThrow().bytes());
    }

    private void assertRejected(byte[] bytes, String message) throws IOException {
        var file = Files.write(directory.resolve("invalid.synmodel"), bytes);
        var pathFailure = assertThrows(IOException.class, () -> ArtifactMigration.load(file));
        assertTrue(pathFailure.getMessage().contains(message), pathFailure::getMessage);
        var streamFailure = assertThrows(IOException.class, () ->
                ArtifactMigration.readFrom(new ByteArrayInputStream(bytes), bytes.length, LIMITS));
        assertTrue(streamFailure.getMessage().contains(message), streamFailure::getMessage);
    }

    private static byte[] resign(byte[] bytes) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        int end = bytes.length - SHA256_BYTES;
        digest.update(bytes, 0, end);
        System.arraycopy(digest.digest(), 0, bytes, end, SHA256_BYTES);
        return bytes;
    }
}
