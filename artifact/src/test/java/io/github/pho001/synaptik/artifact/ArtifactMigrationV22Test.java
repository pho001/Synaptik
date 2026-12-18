package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.LegacyV22Fixture;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class ArtifactMigrationV22Test {
    // Archived source-free V22 release of the Workbench Tone classifier.
    private static final String TONE = "tone-classifier-v22.synmodel";
    // Written by V22 Artifacts.writeTo: the seeded (42) scalar-feature Linear model "probe",
    // with an explicit checkpoint (1.25f weight, -0.0f bias) and opaque run bytes.
    private static final String AUTHORED = "authored-run-v22.synmodel";
    // Edited by the V22 SDK: a descriptor-matched ReLU inserted immediately before the trained Tone model's Tanh.
    private static final String EDITED_TONE = "edited-tone-v22.synmodel";
    private static final ArtifactLimits LIMITS = ArtifactLimits.defaults();
    private static final int INFERENCE_RECEIPT_OFFSET = Long.BYTES + Integer.BYTES + Byte.BYTES;
    private static final int SHA256_BYTES = 32;

    @TempDir Path directory;

    @Test void importsTwoConsecutiveV22BlocksWithoutConsumingTheSibling() throws IOException {
        byte[] tone = fixture(TONE);
        byte[] authored = fixture(AUTHORED);
        var source = new ByteArrayInputStream(ByteBuffer.allocate(tone.length + authored.length)
                .put(tone).put(authored).array());

        assertCurrentReaderRejects(Files.write(directory.resolve(TONE), tone), tone);
        assertCurrentReaderRejects(Files.write(directory.resolve(AUTHORED), authored), authored);

        var structural = ArtifactMigration.readFrom(source, tone.length, LIMITS);
        assertTrue(structural.model().program().source().isEmpty());
        var structure = structural.hierarchy().orElseThrow();
        assertEquals(List.of("Linear", "Tanh", "Linear"), structure.children().stream()
                .map(child -> child.layer().kind()).toList());
        assertEquals(12L, structure.layer().inputs().getFirst().shape().dimension(1).staticSize().orElseThrow());
        assertEquals(2L, structure.layer().outputs().getFirst().shape().dimension(1).staticSize().orElseThrow());
        assertEquals(0x3e5c5310, structural.model().state().data("layers/0/weight").get(ValueLayout.JAVA_INT_UNALIGNED, 0));

        var streamed = ArtifactMigration.readFrom(source, authored.length, LIMITS).model();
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
        var artifact = ArtifactMigration.load(alias.resolve(AUTHORED)).model();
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
        var model = opened.archive().model();
        assertAuthoredContent(model);
        assertEquals(Artifacts.versionToken(historical), opened.versionToken());
        assertEquals(directory.toRealPath(), model.runSection().orElseThrow().directory().orElseThrow());

        var replacement = directory.resolve(TONE);
        byte[] other = fixture(TONE);
        Files.write(replacement, other);
        Files.move(replacement, historical, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        var refused = assertThrows(IOException.class,
                () -> Artifacts.replace(historical, opened.versionToken(), model));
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

    @Test void conversionOfARealV22ModelCannotReplaceItsInputOrHardLink() throws IOException {
        byte[] original = fixture(TONE);
        var source = Files.write(directory.resolve(TONE), original);
        var alias = Files.createLink(directory.resolve("linked.synmodel"), source);
        for (var destination : List.of(source, alias)) {
            var refusal = assertThrows(IOException.class, () -> ArtifactMigration.migrate(source, destination));
            assertTrue(refusal.getMessage().contains("aliases legacy artifact input"), refusal::getMessage);
            assertArrayEquals(original, Files.readAllBytes(destination));
        }
    }

    @Test void migratesAndReopensTheEditedTrainedToneWithItsTypedConnectionAndFrozenValues() throws IOException {
        var original = fixture(EDITED_TONE);
        var historical = Files.write(directory.resolve(EDITED_TONE), original);
        assertCurrentReaderRejects(historical, original);
        var archive = ArtifactMigration.open(historical, LIMITS).archive();
        assertTrue(archive.hierarchy().isEmpty());
        var before = archive.model();
        assertTrue(before.runSection().isEmpty());

        var migrated = directory.resolve("edited-tone-v23.synmodel");
        ArtifactMigration.migrate(historical, migrated);
        var current = Files.readAllBytes(migrated);
        assertEquals(23, ByteBuffer.wrap(current).getInt(Long.BYTES));
        var after = Artifacts.open(migrated).artifact();
        assertEquals(after.program(), Artifacts.readFrom(new ByteArrayInputStream(current), current.length, LIMITS).program());
        assertEquals(before.program(), after.program());
        assertFrozenState(before, after);
        assertArrayEquals(original, Files.readAllBytes(historical));

        var oldTone = fixture(TONE);
        var trained = ArtifactMigration.readFrom(new ByteArrayInputStream(oldTone), oldTone.length, LIMITS).model();
        assertFrozenState(trained, after);
        var revision = ModelRevision.open(after);
        var authored = revision.authoredSource().orElseThrow();
        var relu = child(authored.structure(), "pre-activation");
        var tanh = child(authored.structure(), "layers/1");
        assertEquals(relu.layer().outputs().getFirst(), tanh.layer().inputs().getFirst());
        assertEquals(relu.anchor().orElseThrow().result(), new AuthoredPorts(authored.graph()).inputs(tanh).getFirst());

        var use = relu.useId().orElseThrow();
        var renamed = directory.resolve("renamed-tone-v23.synmodel");
        Artifacts.save(renamed, revision.withUseName(use, "calibration").build(true).artifact());
        var reopened = Artifacts.load(renamed);
        var source = ModelRevision.open(reopened).authoredSource().orElseThrow();
        var calibration = child(source.structure(), "calibration");
        assertEquals(Optional.of(use), calibration.useId());
        assertEquals(calibration.anchor().orElseThrow().result(),
                new AuthoredPorts(source.graph()).inputs(child(source.structure(), "layers/1")).getFirst());
        assertEquals(after.program().inference(), reopened.program().inference());
        assertEquals(after.program().training(), reopened.program().training());
        assertEquals(after.program().evaluation(), reopened.program().evaluation());
        assertEquals(after.program().phaseOrigins(), reopened.program().phaseOrigins());
        assertFrozenState(after, reopened);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void preservesLegacyEditorSettingsAfterAnAuthoredRename(boolean hasDestinationLoss) throws IOException {
        var original = Files.write(directory.resolve(TONE), fixture(TONE));
        var old = ArtifactMigration.load(original);
        var tree = old.hierarchy().orElseThrow();
        var name = tree.children().getFirst().layer().name();
        var attributes = new LinkedHashMap<>(tree.attributes());
        attributes.put("workbench.direction", "RIGHT");
        attributes.put("workbench.position/input", "15 25");
        attributes.put("workbench.position/layer/" + name, "65 95");
        attributes.put("workbench.features/0", "SYMBOLIC features");
        attributes.put("studio.training.loss", "DENSE");
        attributes.put("studio.training.output", "0");
        var properties = new LinkedHashMap<>(Map.of("user.key", "preserve", "workbench.position/input", "30 40"));
        if (hasDestinationLoss) properties.put("studio.training.loss", "MSE");
        var description = new ModelMetadata("third-party", "", "", "", 0, "", properties, "", Map.of());
        var program = old.model().program().withMetadata(description);
        var legacy = directory.resolve("placed-v22.synmodel");
        var hierarchy = new ModelStructure(tree.layer(), tree.children(), attributes);
        LegacyV22Fixture.save(legacy, new ArtifactMigration.Archive(new ModelArtifact(program, old.model().state()),
                Optional.of(hierarchy)));

        var target = directory.resolve("placed-v23.synmodel");
        ArtifactMigration.migrate(legacy, target);
        var revision = ModelRevision.open(Artifacts.load(target));
        var id = child(revision.definition(), name).useId().orElseThrow();
        var renamed = directory.resolve("placed-renamed-v23.synmodel");
        Artifacts.save(renamed, revision.withUseName(id, "hidden").build(true).artifact());
        var metadata = Artifacts.load(renamed).program().metadata().orElseThrow();
        assertEquals("third-party", metadata.graphName());
        assertEquals(Map.of("user.key", "preserve", "workbench.direction", "RIGHT",
                "workbench.position/input", "30 40", "workbench.position/use/" + id, "65 95",
                "workbench.features/0", "SYMBOLIC features", "studio.training.loss", hasDestinationLoss ? "MSE" : "DENSE",
                "studio.training.output", "0"), metadata.properties());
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

    @Test void copiesAlreadyAuthoredAndCapturedV22WithoutChangingTheProgramOrState() throws Exception {
        var authored = Files.write(directory.resolve("authored-v22.synmodel"), withoutRun(fixture(AUTHORED)));
        var v1 = directory.resolve("captured-v1.synmodel");
        try (var resource = getClass().getResourceAsStream("/legacy/model-v1.synmodel")) {
            assertNotNull(resource);
            Files.copy(resource, v1);
        }
        // Encode the captured archive as a source-free V22 fixture, not as a mislabeled current document.
        var captured = directory.resolve("captured-v22.synmodel");
        LegacyV22Fixture.save(captured, ArtifactMigration.load(v1));
        for (var source : List.of(authored, captured)) {
            var archive = ArtifactMigration.load(source);
            var before = archive.model();
            assertEquals(source.equals(authored), before.program().source().isPresent());
            assertTrue(archive.hierarchy().isEmpty());
            assertTrue(before.runSection().isEmpty());

            var destination = directory.resolve("converted-" + source.getFileName());
            ArtifactMigration.migrate(source, destination);
            var copied = Artifacts.load(destination);
            assertEquals(before.program(), copied.program());
            assertTrue(copied.runSection().isEmpty());
            assertFrozenState(before, copied);
            var bytes = Files.readAllBytes(destination);
            assertEquals(23, ByteBuffer.wrap(bytes).getInt(Long.BYTES));
            assertThrows(IOException.class, () -> ArtifactMigration.load(destination));
            assertThrows(IOException.class, () -> ArtifactMigration.open(destination, LIMITS));
            assertThrows(IOException.class, () ->
                    ArtifactMigration.readFrom(new ByteArrayInputStream(bytes), bytes.length, LIMITS));
            var notConverted = directory.resolve("already-current.synmodel");
            assertThrows(IOException.class, () -> ArtifactMigration.migrate(destination, notConverted));
            assertFalse(Files.exists(notConverted));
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

    private static void assertCurrentReaderRejects(Path path, byte[] bytes) {
        for (var failure : List.of(
                assertThrows(IOException.class, () -> Artifacts.load(path)),
                assertThrows(IOException.class, () -> Artifacts.open(path)),
                assertThrows(IOException.class, () ->
                        Artifacts.readFrom(new ByteArrayInputStream(bytes), bytes.length, LIMITS)))) {
            assertTrue(failure.getMessage().contains("V22") && failure.getMessage().contains("ArtifactMigration"),
                    failure::getMessage);
        }
    }

    private static ModelStructure child(ModelStructure root, String name) {
        return root.children().stream().filter(use -> use.layer().name().equals(name)).findFirst().orElseThrow();
    }

    private static void assertFrozenState(ModelArtifact expected, ModelArtifact actual) {
        assertEquals(expected.storedValues(), actual.storedValues());
        assertEquals(expected.state().schema(), actual.state().schema());
        for (var entry : expected.state().schema().entries())
            assertEquals(-1L, expected.state().data(entry.name()).mismatch(actual.state().data(entry.name())), entry.name());
    }

    /** Derives the standalone authored V22 case while preserving all admitted phase and checkpoint bytes. */
    private static byte[] withoutRun(byte[] original) throws Exception {
        var input = ByteBuffer.wrap(original);
        input.position(INFERENCE_RECEIPT_OFFSET + 3 * SHA256_BYTES);
        for (int section = 0; section < 7; section++) {
            int length = Math.toIntExact(input.getLong());
            input.position(input.position() + length);
        }
        int runOffset = input.position();
        int runLength = Math.toIntExact(input.getLong());
        assertTrue(runLength > 0);
        int checkpointOffset = input.position() + runLength;
        var standalone = ByteBuffer.allocate(original.length - runLength);
        standalone.put(original, 0, runOffset).putLong(-1)
                .put(original, checkpointOffset, original.length - checkpointOffset);
        return resign(standalone.array());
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
