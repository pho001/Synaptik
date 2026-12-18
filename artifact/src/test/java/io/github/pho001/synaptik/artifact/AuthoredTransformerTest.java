package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.LegacyV22Fixture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.LegacyModelTrace;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerDecoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerEncoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredTransformerTest {
    @ParameterizedTest
    @EnumSource(value = LegacyModelTrace.Mode.class, names = {"BLOCKS", "TRANSFORMERS"})
    void reconstructsADecoderSavedBeforeItsNativeBoundary(LegacyModelTrace.Mode mode, @TempDir Path temp) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var memory = input.withShape(Shape.of(1, 3, 6));
        var options = TransformerDecoder.Options.defaults(2, 6, PrecisionPolicy.FLOAT32, 19).paddingMask(true)
                .normalization(TransformerNormalization.RMS_NORM);
        var legacy = LegacyModelTrace.evaluate(mode, () -> TransformerDecoder.create("dec", input, memory, options));
        var path = temp.resolve("legacy-decoder.synmodel");
        LegacyV22Fixture.save(path, legacy);
        var saved = ArtifactMigration.load(path);
        assertTrue(saved.program().source().isEmpty(), "must enter the reader's historical reconstruction path");
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        assertEquals("TransformerDecoder", revision.definition().layer().kind());
        assertEquals(legacy.inputDescriptors(), revision.build(true).model().orElseThrow().inputDescriptors());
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
