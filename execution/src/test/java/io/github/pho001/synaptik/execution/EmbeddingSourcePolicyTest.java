package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.embedding.EmbeddingRow;
import io.github.pho001.synaptik.execution.embedding.EmbeddingSources;
import io.github.pho001.synaptik.execution.embedding.MissingTokens;
import io.github.pho001.synaptik.nn.layers.EmbeddingBuilder;
import io.github.pho001.synaptik.nn.layers.EmbeddingWeights;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class EmbeddingSourcePolicyTest {
    @TempDir Path directory;

    @Test void defaultsPreserveExactIdsAndRejectMissingOrdinaryTokens() throws Exception {
        Path path = source("right 3 4\nleft 1 2\nLEFT 90 91\n");
        var tokenizer = WhitespaceTokenizer.of(List.of("left", "right"));
        EmbeddingWeights weights = EmbeddingSources.glove(path).alignTo(tokenizer).load();
        assertEquals(4, weights.vocabularySize());
        assertEquals(2, weights.embeddingSize());
        assertArrayEquals(new float[]{0, 0, 0, 0, 1, 2, 3, 4}, values(weights));
        var missing = EmbeddingSources.glove(path).alignTo(WhitespaceTokenizer.of(List.of("Left")));
        assertTrue(assertThrows(IllegalArgumentException.class, missing::load).getMessage().contains("Left"));
    }

    @Test void meanUsesFoundOrdinaryRowsAndUnknownCopiesDoNotAliasReservedRows() throws Exception {
        Path path = source("outside 100 200\nb 4 8\na 2 4\n");
        EmbeddingWeights weights = EmbeddingSources.glove(path)
                .alignTo(WhitespaceTokenizer.of(List.of("b", "missing", "a")))
                .padding(EmbeddingRow.fromToken("outside")).unknown(EmbeddingRow.mean())
                .missingTokens(MissingTokens.USE_UNKNOWN).load();
        assertArrayEquals(new float[]{100, 200, 3, 6, 4, 8, 3, 6, 2, 4}, values(weights));
    }

    @Test void exactOverrideTokensAreRequestedOnceAndCanAlsoBeOrdinaryTokens() throws Exception {
        Path path = source("a 1 2\n<UNK> 7 9\n<unk> -1 -2\n");
        EmbeddingWeights weights = EmbeddingSources.glove(path)
                .alignTo(WhitespaceTokenizer.of(List.of("a", "<UNK>", "missing")))
                .padding(EmbeddingRow.fromToken("<UNK>")).unknown(EmbeddingRow.fromToken("<UNK>"))
                .missingTokens(MissingTokens.ZERO).load();
        assertArrayEquals(new float[]{7, 9, 7, 9, 1, 2, 7, 9, 0, 0}, values(weights));
    }

    @Test void paddingMeanDoesNotIncludeTheExplicitUnknownOverride() throws Exception {
        EmbeddingWeights weights = EmbeddingSources.glove(source("a 2 6\nextra 100 200\n"))
                .alignTo(WhitespaceTokenizer.of(List.of("missing", "a")))
                .padding(EmbeddingRow.mean()).unknown(EmbeddingRow.fromToken("extra"))
                .missingTokens(MissingTokens.ZERO).load();
        assertArrayEquals(new float[]{2, 6, 100, 200, 0, 0, 2, 6}, values(weights));
    }

    @Test void undefinedMeanAndMissingOverrideAreErrorsEvenWhenOrdinaryOovIsAllowed() throws Exception {
        Path path = source("extra 1 2\n");
        var noFound = EmbeddingSources.glove(path).alignTo(WhitespaceTokenizer.of(List.of("missing")))
                .padding(EmbeddingRow.fromToken("extra")).unknown(EmbeddingRow.mean())
                .missingTokens(MissingTokens.ZERO);
        assertTrue(assertThrows(IllegalArgumentException.class, noFound::load).getMessage().contains("Mean"));
        var noOverride = EmbeddingSources.glove(path).alignTo(WhitespaceTokenizer.of(List.of()))
                .unknown(EmbeddingRow.fromToken("absent")).missingTokens(MissingTokens.ZERO);
        assertTrue(assertThrows(IllegalArgumentException.class, noOverride::load).getMessage().contains("absent"));
        assertThrows(IllegalArgumentException.class, () -> EmbeddingSources.glove(path)
                .alignTo(WhitespaceTokenizer.of(List.of())).padding(EmbeddingRow.mean()).load());
    }

    @Test void loadIsTheOnlyIoBoundaryAndItsSnapshotSurvivesBuilderAndFileChanges() throws Exception {
        Path path = directory.resolve("deferred.txt");
        var builder = EmbeddingSources.glove(path);
        assertThrows(IllegalStateException.class, builder::load);
        builder.alignTo(WhitespaceTokenizer.of(List.of("a")));
        assertThrows(IOException.class, builder::load);
        Files.writeString(path, "a 1 2\n");
        EmbeddingWeights loaded = builder.load();
        builder.alignTo(WhitespaceTokenizer.of(List.of())).unknown(EmbeddingRow.mean());
        Files.delete(path);
        assertArrayEquals(new float[]{0, 0, 0, 0, 1, 2}, values(loaded));
    }

    @Test void emptyOrdinaryVocabularyStillInfersSourceDimension() throws Exception {
        EmbeddingWeights weights = EmbeddingSources.glove(source("unused 1 2 3\n"))
                .alignTo(WhitespaceTokenizer.of(List.of())).load();
        assertEquals(2, weights.vocabularySize());
        assertEquals(3, weights.embeddingSize());
        assertArrayEquals(new float[6], values(weights));
    }

    @Test void finiteF32MeansDoNotOverflowDuringAccumulation() throws Exception {
        String maximum = Float.toString(Float.MAX_VALUE);
        EmbeddingWeights weights = EmbeddingSources.glove(source("a " + maximum + " " + maximum
                        + "\nb " + maximum + " -" + maximum + "\n"))
                .alignTo(WhitespaceTokenizer.of(List.of("a", "b")))
                .unknown(EmbeddingRow.mean()).load();
        assertArrayEquals(new float[]{0, 0, Float.MAX_VALUE, 0,
                Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE}, values(weights));
    }

    private Path source(String text) throws IOException {
        Path path = directory.resolve("vectors.txt");
        Files.writeString(path, text);
        return path;
    }

    private static float[] values(EmbeddingWeights weights) {
        var model = EmbeddingBuilder.pretrained("table", new TensorDescriptor(DataType.INT64, Shape.of(1)), weights)
                .build();
        byte[] bytes = model.initialState().data(model.parameters().getFirst()).toArray(JAVA_BYTE);
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer();
        float[] values = new float[buffer.remaining()];
        buffer.get(values);
        return values;
    }
}
