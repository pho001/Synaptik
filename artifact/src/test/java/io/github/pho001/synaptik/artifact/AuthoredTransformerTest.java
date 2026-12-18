package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerDecoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerEncoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredTransformerTest {
    @Test void promotesFrozenV22DecoderWithMaskedTargetAndMemory(@TempDir Path temp) throws IOException {
        // The V22 SDK's BLOCKS and TRANSFORMERS traces produced identical bytes for
        // dec: 2 heads, FFN width 6, FLOAT32, seed 19, both padding masks, RMS_NORM.
        var archive = temp.resolve("decoder-mask-rms-v22.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/" + archive.getFileName())) {
            assertNotNull(fixture);
            Files.copy(fixture, archive);
        }
        assertEquals(22, ByteBuffer.wrap(Files.readAllBytes(archive)).getInt(Long.BYTES));
        var saved = ArtifactMigration.load(archive);
        assertTrue(saved.program().source().isEmpty());
        assertEquals("TransformerDecoder", saved.program().structure().orElseThrow().layer().kind());

        var current = temp.resolve("promoted-decoder.synmodel");
        ArtifactMigration.migrate(archive, current);
        var promoted = Artifacts.load(current);
        assertTrue(promoted.program().structure().isEmpty());
        assertEquals(saved.program().inference(), promoted.program().inference());
        assertEquals(saved.program().inputNames(), promoted.program().inputNames());
        assertEquals(saved.program().outputNames(), promoted.program().outputNames());
        assertEquals(saved.state().schema(), promoted.state().schema());
        for (var entry : saved.state().schema().entries())
            assertEquals(-1L, saved.state().data(entry.name()).mismatch(promoted.state().data(entry.name())), entry.name());
        var revision = ModelRevision.open(promoted);
        var source = revision.authoredSource().orElseThrow();
        assertEquals("TransformerDecoder", source.structure().layer().kind());
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var model = revision.build(true).model().orElseThrow();
        assertEquals(List.of(input, input.withShape(Shape.of(1, 3, 6)),
                new TensorDescriptor(DataType.BOOL, Shape.of(1, 2)), new TensorDescriptor(DataType.BOOL, Shape.of(1, 3))),
                model.inputDescriptors());
        assertEquals(List.of(input), model.outputDescriptors());
    }

    @Test void reinitializesEveryDeclaredTransformerSlotAtItsOwnSavedSeed(@TempDir Path temp) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var memory = input.withShape(Shape.of(1, 3, 6));
        var feed = FeedForward.create("feed", input, FeedForward.Options.defaults(6, PrecisionPolicy.FLOAT32, 13)
                .bias(false).activation(FeedForward.Activation.SWIGLU).dropout(.2));
        assertFalse(feed.schema().entries().stream().anyMatch(entry -> entry.name().endsWith("/bias")));
        var encoder = TransformerEncoder.create("enc", input, TransformerEncoder.Options.defaults(2, 6, PrecisionPolicy.FLOAT32, 17)
                .normalization(TransformerNormalization.RMS_NORM).dropout(.2).attentionDropout(.15));
        var decoder = TransformerDecoder.create("dec", input, memory, TransformerDecoder.Options.defaults(2, 6, PrecisionPolicy.FLOAT32, 19)
                .dropout(.2).attentionDropout(.15).paddingMask(true));
        for (Model original : List.of(feed, encoder, decoder)) {
            var model = original.withTrainableParameters(List.of(original.trainableParameters().getLast()));
            var initial = model.initialState();
            var path = temp.resolve(model.structure().layer().name() + ".synmodel");
            Artifacts.save(path, ModelPreparation.inference(model, initial));
            var revision = ModelRevision.open(Artifacts.load(path));
            var source = revision.authoredSource().orElseThrow();
            assertEquals(model.trainableParameters(), source.trainableParameters());
            var cold = revision.build(false);
            assertTrue(cold.retained().isEmpty());
            assertEquals(initial.schema().entries(), cold.initialized());
            for (var entry : initial.schema().entries())
                assertEquals(-1L, initial.data(entry.name()).mismatch(cold.artifact().state().data(entry.name())), entry.name());
        }
    }
}
