package io.github.pho001.synaptik.data.embedding;

import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class EmbeddingSourcePolicyTest {
    @TempDir Path directory;

    @Test void defaultsPreserveExactIdsAndRejectMissingOrdinaryTokens() throws Exception {
        Path path = source("right 3 4\nleft 1 2\nLEFT 90 91\n");
        var tokenizer = WhitespaceTokenizer.of(List.of("left", "right"));
        var weights = new GloveSource(path).alignTo(tokenizer).load();
        assertEquals(4, weights.rows());
        assertEquals(2, weights.dimension());
        assertArrayEquals(new float[]{0, 0, 0, 0, 1, 2, 3, 4}, weights.values());
        var missing = new GloveSource(path).alignTo(WhitespaceTokenizer.of(List.of("Left")));
        assertTrue(assertThrows(IllegalArgumentException.class, missing::load).getMessage().contains("Left"));
    }

    @Test void meanUsesFoundOrdinaryRowsAndUnknownCopiesDoNotAliasReservedRows() throws Exception {
        Path path = source("outside 100 200\nb 4 8\na 2 4\n");
        var weights = new GloveSource(path)
                .alignTo(WhitespaceTokenizer.of(List.of("b", "missing", "a")))
                .padding(EmbeddingRow.fromToken("outside")).unknown(EmbeddingRow.mean())
                .missingTokens(MissingTokens.USE_UNKNOWN).load();
        assertArrayEquals(new float[]{100, 200, 3, 6, 4, 8, 3, 6, 2, 4}, weights.values());
    }

    @Test void exactOverrideTokensAreRequestedOnceAndCanAlsoBeOrdinaryTokens() throws Exception {
        Path path = source("a 1 2\n<UNK> 7 9\n<unk> -1 -2\n");
        var weights = new GloveSource(path)
                .alignTo(WhitespaceTokenizer.of(List.of("a", "<UNK>", "missing")))
                .padding(EmbeddingRow.fromToken("<UNK>")).unknown(EmbeddingRow.fromToken("<UNK>"))
                .missingTokens(MissingTokens.ZERO).load();
        assertArrayEquals(new float[]{7, 9, 7, 9, 1, 2, 7, 9, 0, 0}, weights.values());
    }

    @Test void paddingMeanDoesNotIncludeTheExplicitUnknownOverride() throws Exception {
        var weights = new GloveSource(source("a 2 6\nextra 100 200\n"))
                .alignTo(WhitespaceTokenizer.of(List.of("missing", "a")))
                .padding(EmbeddingRow.mean()).unknown(EmbeddingRow.fromToken("extra"))
                .missingTokens(MissingTokens.ZERO).load();
        assertArrayEquals(new float[]{2, 6, 100, 200, 0, 0, 2, 6}, weights.values());
    }

    @Test void undefinedMeanAndMissingOverrideAreErrorsEvenWhenOrdinaryOovIsAllowed() throws Exception {
        Path path = source("extra 1 2\n");
        var noFound = new GloveSource(path).alignTo(WhitespaceTokenizer.of(List.of("missing")))
                .padding(EmbeddingRow.fromToken("extra")).unknown(EmbeddingRow.mean())
                .missingTokens(MissingTokens.ZERO);
        assertTrue(assertThrows(IllegalArgumentException.class, noFound::load).getMessage().contains("Mean"));
        var noOverride = new GloveSource(path).alignTo(WhitespaceTokenizer.of(List.of()))
                .unknown(EmbeddingRow.fromToken("absent")).missingTokens(MissingTokens.ZERO);
        assertTrue(assertThrows(IllegalArgumentException.class, noOverride::load).getMessage().contains("absent"));
        assertThrows(IllegalArgumentException.class, () -> new GloveSource(path)
                .alignTo(WhitespaceTokenizer.of(List.of())).padding(EmbeddingRow.mean()).load());
    }

    @Test void loadIsTheOnlyIoBoundaryAndItsSnapshotSurvivesBuilderAndFileChanges() throws Exception {
        Path path = directory.resolve("deferred.txt");
        var builder = new GloveSource(path);
        assertThrows(IllegalStateException.class, builder::load);
        builder.alignTo(WhitespaceTokenizer.of(List.of("a")));
        assertThrows(IOException.class, builder::load);
        Files.writeString(path, "a 1 2\n");
        var loaded = builder.load();
        var second = builder.load();
        second.values()[4] = -1;
        assertEquals(-1f, second.values()[4]);
        builder.alignTo(WhitespaceTokenizer.of(List.of())).unknown(EmbeddingRow.mean());
        Files.delete(path);
        assertArrayEquals(new float[]{0, 0, 0, 0, 1, 2}, loaded.values());
    }

    @Test void emptyOrdinaryVocabularyStillInfersSourceDimension() throws Exception {
        var weights = new GloveSource(source("unused 1 2 3\n"))
                .alignTo(WhitespaceTokenizer.of(List.of())).load();
        assertEquals(2, weights.rows());
        assertEquals(3, weights.dimension());
        assertArrayEquals(new float[6], weights.values());
    }

    @Test void finiteF32MeansDoNotOverflowDuringAccumulation() throws Exception {
        String maximum = Float.toString(Float.MAX_VALUE);
        var weights = new GloveSource(source("a " + maximum + " " + maximum
                        + "\nb " + maximum + " -" + maximum + "\n"))
                .alignTo(WhitespaceTokenizer.of(List.of("a", "b")))
                .unknown(EmbeddingRow.mean()).load();
        assertArrayEquals(new float[]{0, 0, Float.MAX_VALUE, 0,
                Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE}, weights.values());
    }

    private Path source(String text) throws IOException {
        Path path = directory.resolve("vectors.txt");
        Files.writeString(path, text);
        return path;
    }
}
