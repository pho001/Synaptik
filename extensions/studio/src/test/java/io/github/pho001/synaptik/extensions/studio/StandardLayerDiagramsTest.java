package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.layers.*;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerEncoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class StandardLayerDiagramsTest {
    private static final TensorDescriptor BTC = descriptor(DataType.FLOAT32, 2, 3, 8);
    private static final TensorDescriptor MEMORY = descriptor(DataType.FLOAT32, 2, 5, 12);
    private static final TensorDescriptor VALID = descriptor(DataType.BOOL, 2, 3);
    private static final TensorDescriptor MEMORY_VALID = descriptor(DataType.BOOL, 2, 5);

    @Test void allBuiltInLeafFamiliesHaveNavigableInternalViewsAndBothLayoutsKeepTheirMetadata() {
        var models = List.of(
                Model.builder().input(DataType.INT64, 2, 3).embedding(16, 8).build(),
                Model.builder().input(DataType.FLOAT32, 2, 8).relu().tanh().sigmoid().dropout(0.2).batchNorm(1).layerNorm(8).rmsNorm(8).build(),
                Model.builder().input(DataType.FLOAT32, 2, 2, 12).conv1d(4, 3).maxPool1d(2).averagePool1d(2).flatten().build(),
                Model.builder().input(DataType.FLOAT32, 2, 2, 12, 12).conv2d(4, 3, 3).maxPool2d(2, 2).averagePool2d(2, 2).build(),
                Model.builder().input(DataType.FLOAT32, 2, 2, 12, 12, 12).conv3d(4, 3, 3, 3).maxPool3d(2, 2, 2).averagePool3d(2, 2, 2).build(),
                Model.builder().input(BTC).learnedPositions(16).selfAttention(2).feedForward(12, FeedForward.Activation.GELU).transformerEncoder(2, 12).transformerDecoder(2, 12).build(),
                Model.builder().input(DataType.FLOAT32, 2, 2, 3, 4).rotaryPositions(10000).build(),
                Model.builder().input(DataType.FLOAT32, 3, 2, 8).lstm(4).lastTimeStep().build(),
                Model.builder().input(DataType.FLOAT32, 3, 2, 8)
                        .gru(new RecurrentOptions(4, SequenceLengths.SHARED_INPUT)).finalHidden().build(),
                Model.builder().input(BTC).input("key", MEMORY).input("value", MEMORY).crossAttention(2, "key", "value").build());
        var kinds = new HashSet<String>();
        for (var model : models) for (var child : model.structure().children()) {
            kinds.add(child.layer().kind());
            assertTrue(LayerDiagrams.supports(child), "Missing built-in family " + child.layer().kind());
            assertHierarchy(child);
        }
        assertTrue(kinds.containsAll(List.of("Embedding", "Conv1d", "Conv2d", "Conv3d", "MaxPool1d", "MaxPool2d", "MaxPool3d",
                "AveragePool1d", "AveragePool2d", "AveragePool3d", "SelfAttention", "CrossAttention", "TransformerEncoder",
                "TransformerDecoder", "FeedForward", "LayerNorm", "RMSNorm", "BatchNorm", "LearnedPositions", "RotaryPositions",
                "ReLU", "Tanh", "Sigmoid", "Dropout", "Flatten", "LastTimeStep", "FinalHidden")));
    }

    @Test void decoderPreservesCausalSelfAttentionIndependentMemoryMasksAndAllNestedOptions() {
        var model = decoder();
        var layer = model.structure().children().getFirst();
        var diagram = LayerDiagrams.of(layer);
        var self = detail(diagram, "self attention");
        assertEquals("true", self.attributes().get("causal"));
        assertEquals("true", self.attributes().get("rotary"));
        assertEquals("1024.0", self.attributes().get("rotaryBase"));
        assertEquals("0.2", self.attributes().get("dropout"));
        assertEquals("PADDING", self.attributes().get("mask"));
        var cross = detail(diagram, "cross attention");
        assertEquals("false", cross.attributes().get("causal"));
        assertEquals("false", cross.attributes().get("rotary"));
        assertEquals(MEMORY.shape(), cross.layer().inputs().get(1).shape());
        assertEquals(MEMORY_VALID, cross.layer().inputs().get(4));
        assertEquals("RMSNorm", detail(diagram, "cross attention norm").layer().kind());
        var feed = detail(diagram, "feed-forward");
        assertEquals("SWIGLU", feed.attributes().get("activation"));
        assertTrue(LayerDiagrams.of(feed).nodes().stream().anyMatch(node ->
                node.target() instanceof MermaidDiagram.Computation value && value.name().equals("gate projection")));
        assertHierarchy(layer);
    }

    @Test void directFactoriesStoreTheirTypesAndOptionsWithoutNeedingTheFluentBuilder() {
        var encoder = TransformerEncoder.create("encoder", BTC, TransformerEncoder.Options.defaults(2, 12, PrecisionPolicy.FLOAT32, 3));
        var attention = Attention.cross("attention", BTC, MEMORY, MEMORY,
                Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 4).returnWeights(true).mask(Attention.Mask.PADDING).rotary(true));
        var feed = FeedForward.create("ff", BTC, FeedForward.Options.defaults(12, PrecisionPolicy.FLOAT32, 5).bias(false).activation(FeedForward.Activation.SWIGLU));
        for (var model : List.of(encoder, attention, feed)) {
            assertNotEquals("Custom", model.structure().layer().kind());
            assertTrue(LayerDiagrams.supports(model.structure()));
            assertHierarchy(model.structure());
        }
        assertEquals("true", attention.structure().attributes().get("returnWeights"));
        assertEquals(2, attention.outputDescriptors().size());
        assertEquals("false", feed.structure().attributes().get("bias"));
    }

    @Test void cellAndBidirectionalFactoriesExposeTheirActualBoundariesAndBothDirections() {
        var vector = descriptor(DataType.FLOAT32, 2, 8);
        var sequence = descriptor(DataType.FLOAT32, 3, 2, 8);
        var options = InitializationOptions.defaults(3);
        var models = List.of(Recurrent.rnnCell("rnn-cell", vector, 4, PrecisionPolicy.FLOAT32, options),
                Recurrent.gruCell("gru-cell", vector, 4, PrecisionPolicy.FLOAT32, options),
                Recurrent.lstmCell("lstm-cell", vector, 4, PrecisionPolicy.FLOAT32, options),
                Recurrent.bidirectionalRnn("bidi-rnn", sequence, 4,
                        RecurrentInitialState.ZERO, SequenceLengths.FULL, PrecisionPolicy.FLOAT32, options),
                Recurrent.bidirectionalGru("bidi-gru", sequence, 4,
                        RecurrentInitialState.ZERO, SequenceLengths.FULL, PrecisionPolicy.FLOAT32, options),
                Recurrent.bidirectionalLstm("bidi-lstm", sequence, 4,
                        RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT, PrecisionPolicy.FLOAT32, options));
        for (var model : models) {
            assertTrue(LayerDiagrams.supports(model.structure()), model.structure().layer().kind());
            assertHierarchy(model.structure());
            assertEquals(model.inputDescriptors(), model.structure().layer().inputs());
            assertEquals(model.outputDescriptors(), model.structure().layer().outputs());
        }
        var bidirectional = LayerDiagrams.of(models.getLast().structure());
        assertEquals("FORWARD", detail(bidirectional, "forward").attributes().get("direction"));
        assertEquals("REVERSE", detail(bidirectional, "reverse").attributes().get("direction"));
        assertEquals("true", detail(bidirectional, "reverse").attributes().get("lengthAware"));
        assertEquals(5, models.getLast().outputDescriptors().size());
    }

    @Test void savedTransformerRetainsNestedNavigationAndCapturedAttentionCanAlsoBeOpened(@TempDir Path directory) throws Exception {
        var model = decoder();
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var declarations = new ArrayList<>(inputs);
        declarations.addAll(model.stateInputs().values());
        var graph = StateCapture.capture(CaptureRequest.forward(model.forward(inputs)).withInputs(declarations), model.schema(), model.stateInputs(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(), Optional.empty(), Optional.of(model.structure())), model.initialState());
        var path = directory.resolve("transformer.synmodel");
        Artifacts.save(path, artifact);
        var restored = Artifacts.load(path);
        assertEquals(artifact.program(), restored.program());
        assertHierarchy(restored.program().structure().orElseThrow().children().getFirst());
        var document = ArtifactInspection.from(restored, null, path.toString());
        var decoder = LayerDiagrams.of(restored.program().structure().orElseThrow().children().getFirst());
        var cross = LayerDiagrams.of(detail(decoder, "cross attention"));
        var key = cross.nodes().stream().map(MermaidDiagram.Node::target).filter(target ->
                target instanceof MermaidDiagram.Computation value && value.name().equals("key projection"))
                .map(target -> (MermaidDiagram.Computation) target).findFirst().orElseThrow();
        assertTrue(ModelDetails.target(document, key).lines().contains("decoder/crossAttention/key/weight: float32[8,12]"));
        var region = document.roots().getFirst();
        int attentions = 0;
        for (int i = 0; i < region.graph().nodes().size(); i++) {
            var candidate = StandardLayerDiagrams.operation(region, i);
            if (candidate.isPresent() && candidate.orElseThrow().layer().kind().equals("ScaledDotProductAttention")) {
                assertHierarchy(candidate.orElseThrow()); attentions++;
            }
        }
        assertEquals(2, attentions);
    }

    @Test void capturedBfloatScalarMetadataAndAttentionWeightPublicationArePreserved() {
        var x = Tensor.input(descriptor(DataType.BFLOAT16, 2, 3, 8));
        var normalized = x.layerNorm(Shape.of(8), ScalarValue.bfloat16(0.125f));
        var attended = normalized.scaledDotProductAttention(x, x,
                new ScaledDotProductAttentionParameters(Optional.of(ScalarValue.bfloat16(0.5f)), false));
        var region = new ArtifactInspection.Region("inference", GraphCapture.capture(List.of(attended)).graph());
        var found = new HashSet<String>();
        for (int index = 0; index < region.graph().nodes().size(); index++) {
            var candidate = StandardLayerDiagrams.operation(region, index);
            if (candidate.isEmpty()) continue;
            var scope = candidate.orElseThrow(); found.add(scope.layer().kind());
            assertHierarchy(scope);
            if (scope.layer().kind().equals("LayerNorm")) assertEquals("0.125", scope.attributes().get("epsilon"));
            if (scope.layer().kind().equals("ScaledDotProductAttention")) assertEquals("0.5", scope.attributes().get("scale"));
        }
        assertEquals(java.util.Set.of("LayerNorm", "ScaledDotProductAttention"), found);
        for (boolean weights : List.of(false, true)) {
            var model = Attention.self("attention", BTC, Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 3).returnWeights(weights));
            var core = detail(LayerDiagrams.of(model.structure()), "scaled dot-product attention");
            assertEquals(Boolean.toString(weights), core.attributes().get("returnWeights"));
        }
    }

    private static Model decoder() {
        return Model.builder().input(BTC).input("memory", MEMORY).input("valid", VALID).input("memoryValid", MEMORY_VALID)
                .named("decoder").transformerDecoder(2, 12, "memory", options -> options.paddingMask(true)
                        .normalization(TransformerNormalization.RMS_NORM).feedForward(FeedForward.Activation.SWIGLU)
                        .dropout(0.1).attentionDropout(0.2).rotary(true).rotaryBase(1024), "valid", "memoryValid").build();
    }

    private static ModelStructure detail(MermaidDiagram diagram, String name) {
        return diagram.nodes().stream().map(MermaidDiagram.Node::target).filter(target -> target instanceof MermaidDiagram.Computation value && value.name().equals(name))
                .map(target -> ((MermaidDiagram.Computation) target).detail().orElseThrow()).findFirst().orElseThrow();
    }

    private static void assertHierarchy(ModelStructure root) {
        var scopes = new ArrayList<ModelStructure>(); scopes.add(root);
        for (int at = 0; at < scopes.size(); at++) {
            assertTrue(scopes.size() < 200, "logical scopes must terminate at primitives");
            var scope = scopes.get(at);
            assertTrue(LayerDiagrams.supports(scope), "Missing nested scope " + scope.layer().kind());
            var diagram = LayerDiagrams.of(scope);
            for (var node : diagram.nodes()) if (node.target() instanceof MermaidDiagram.Computation value) {
                value.detail().ifPresent(scopes::add);
                var content = ModelDetails.target(null, value);
                assertTrue(content.lines().contains("Equation: " + value.equation()));
            }
            for (boolean horizontal : List.of(false, true)) {
                var canvas = MermaidRenderer.render(diagram, horizontal);
                for (int i = 0; i < diagram.nodes().size(); i++) {
                    var card = MermaidCard.of(i, diagram.nodes().get(i)); var box = canvas.box(i);
                    assertTrue(canvas.lines().get(box.y() + 1).contains(card.header()), scope.layer().name());
                    for (int row = 0; row < card.body().size(); row++)
                        assertTrue(canvas.lines().get(box.y() + 3 + row).contains(card.body().get(row)), scope.layer().name());
                }
            }
        }
    }
    private static TensorDescriptor descriptor(DataType type, long... shape) { return new TensorDescriptor(type, Shape.of(shape)); }
}
