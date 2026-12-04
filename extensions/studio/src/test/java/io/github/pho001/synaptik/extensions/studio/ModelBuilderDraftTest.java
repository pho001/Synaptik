package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ModelBuilderDraftTest {
    private static final TensorDescriptor INPUT = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 32));
    @TempDir Path directory;

    @Test void insertionTargetsASecondInputOrASpecificPublishedOutput() {
        var draft = ModelRevision.create(List.of(INPUT, INPUT), PrecisionPolicy.FLOAT32);
        var divide = ModelBuilderDraft.attribute(ModelBuilderDraft.node("divide", "Divide", INPUT), "input/0", "in:0");
        divide = ModelBuilderDraft.attribute(divide, "input/1", "in:1");
        var root = new ModelStructure(draft.definition().layer(), List.of(divide),
                java.util.Map.of("precision", "FLOAT32", "output/0", "out:0:divide", "output/1", "out:0:divide"));
        var choices = ModelBuilderDraft.before(root, 0);
        assertEquals(List.of("Numerator ← input 0", "Denominator ← input 1"),
                choices.stream().map(ModelBuilderDraft.Insertion::label).toList());
        var before = ModelBuilderDraft.insert(root, choices.getLast(), ModelBuilderDraft.node("limit", "ReLU", INPUT));
        assertEquals("in:1", before.children().getFirst().attributes().get("input/0"));
        assertEquals("in:0", before.children().getLast().attributes().get("input/0"));
        assertEquals("out:0:limit", before.children().getLast().attributes().get("input/1"));

        var publications = ModelBuilderDraft.after(before, 1);
        assertEquals(List.of("Output 0 → Model output 0", "Output 0 → Model output 1"),
                publications.stream().map(ModelBuilderDraft.Insertion::label).toList());
        var after = ModelBuilderDraft.insert(before, publications.getLast(), ModelBuilderDraft.node("last", "Linear", INPUT));
        assertEquals("out:0:divide", after.attributes().get("output/0"));
        assertEquals("out:0:last", after.attributes().get("output/1"));
        assertDoesNotThrow(() -> draft.withDefinition(after).build(true));
    }

    @Test void orderedArithmeticRunsWithTheConnectedOperandOrder() throws Exception {
        var tensor = descriptor(DataType.FLOAT32, 2);
        var boundary = List.of(tensor, tensor);
        var revision = ModelRevision.create(boundary, PrecisionPolicy.FLOAT32);
        var children = List.of(
                new ModelStructure(ModelBuilderDraft.node("difference", "Subtract", tensor).layer(),
                        List.of(), java.util.Map.of("input/0", "in:0", "input/1", "in:1")),
                new ModelStructure(ModelBuilderDraft.node("quotient", "Divide", tensor).layer(),
                        List.of(), java.util.Map.of("input/0", "in:0", "input/1", "in:1")));
        var definition = new ModelStructure(revision.definition().layer(), children,
                java.util.Map.of("precision", "FLOAT32", "output/0", "out:0:difference", "output/1", "out:0:quotient"));
        Path file = directory.resolve("arithmetic.synmodel");
        Artifacts.save(file, revision.withDefinition(definition).build(true).artifact());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var inference = Execution.on(runtime).load(file).compileInference()) {
            var values = inference.run(List.of(HostValue.floats(tensor.shape(), 8, 9), HostValue.floats(tensor.shape(), 2, 3)));
            assertArrayEquals(new float[] {6, 6}, values.getFirst().toFloatArray());
            assertArrayEquals(new float[] {4, 3}, values.getLast().toFloatArray());
        }
    }

    @Test void everyCatalogEntryBuildsAndReopensAsAnEditableDefinition() {
        assertAll(BuilderLayerCatalog.kinds().stream().map(kind -> () -> {
            var input = fixtureInput(kind);
            var node = ModelBuilderDraft.node("block", kind, input);
            var inputs = new ArrayList<>(node.layer().inputs());
            switch (kind) {
                case "RNNCell", "GRUCell", "LSTMCell" -> {
                    for (int i = 1; i < inputs.size(); i++) inputs.set(i, descriptor(DataType.FLOAT32, 1, 32));
                }
                case "gatherElements", "gatherNd" -> inputs.set(1, descriptor(DataType.INT64, 1, 1));
                default -> { }
            }
            var wires = new LinkedHashMap<>(node.attributes());
            for (int i = 0; i < inputs.size(); i++) wires.put("input/" + i, "in:" + i);
            var layer = new ModelStructure(node.layer(), node.children(), wires);
            var outputs = node.layer().outputs();
            var attributes = new LinkedHashMap<String, String>();
            attributes.put("precision", "FLOAT32");
            for (int i = 0; i < outputs.size(); i++) attributes.put("output/" + i, ModelBuilderDraft.out("block", i));
            var definition = new ModelStructure(new LayerInfo("model", "Wired", inputs, outputs, List.of()), List.of(layer), attributes);
            var revision = ModelRevision.create(inputs, PrecisionPolicy.FLOAT32);
            var built = assertDoesNotThrow(() -> revision.withDefinition(definition).build(true), kind);
            Path destination = directory.resolve(kind + ".synmodel");
            Artifacts.save(destination, built.artifact());
            var reopened = ModelRevision.open(Artifacts.load(destination));
            assertEquals("", reopened.importDiagnostic(), kind);
            assertEquals(built.model().orElseThrow().outputDescriptors(), reopened.build(true).model().orElseThrow().outputDescriptors(), kind);
        }));
    }

    private static TensorDescriptor fixtureInput(String kind) {
        if (kind.endsWith("1d")) return descriptor(DataType.FLOAT32, 1, 4, 8);
        if (kind.endsWith("2d")) return descriptor(DataType.FLOAT32, 1, 4, 8, 8);
        if (kind.endsWith("3d")) return descriptor(DataType.FLOAT32, 1, 4, 8, 8, 8);
        return switch (kind) {
            case "Embedding", "OneHot" -> descriptor(DataType.INT64, 1, 4);
            case "RotaryPositions" -> descriptor(DataType.FLOAT32, 1, 2, 3, 4);
            case "LearnedPositions", "RNN", "GRU", "LSTM", "RNNScan", "GRUScan", "LSTMScan", "BidirectionalRNN",
                    "BidirectionalGRU", "BidirectionalLSTM", "LastTimeStep", "SelfAttention", "CrossAttention",
                    "TransformerEncoder", "TransformerDecoder" -> descriptor(DataType.FLOAT32, 2, 3, 4);
            default -> descriptor(DataType.FLOAT32, 1, 4);
        };
    }

    private static TensorDescriptor descriptor(DataType type, long... dimensions) {
        return new TensorDescriptor(type, Shape.of(dimensions));
    }

    @Test void groupRejectsIntermediateValuesUsedElsewhereAndDisconnectedChains() {
        var model = chain();
        var third = model.children().getLast();
        var branch = ModelBuilderDraft.attribute(third, "input/0", ModelBuilderDraft.out("head", 0));
        var withBranch = ModelBuilderDraft.replace(model, List.of(2), branch);
        var failure = assertThrows(IllegalArgumentException.class,
                () -> ModelBuilderDraft.repeatGroup(withBranch, 0, 1, "stack"));
        assertTrue(failure.getMessage().contains("intermediate result"));
        var disconnected = ModelBuilderDraft.replace(model, List.of(1),
                ModelBuilderDraft.attribute(model.children().get(1), "input/0", "in:0"));
        assertThrows(IllegalArgumentException.class, () -> ModelBuilderDraft.repeatGroup(disconnected, 0, 1, "stack"));
    }

    @Test void frameworkPreflightChecksTheShapeOfTheWholeGroupAndRespectsSharedWeights() {
        var initial = ModelRevision.create(List.of(INPUT), PrecisionPolicy.FLOAT32);
        var group = ModelBuilderDraft.repeatGroup(chain(), 0, 1, "stack");
        assertEquals(4, initial.withDefinition(group).build(true).artifact().state().schema().entries().size());
        var shared = ModelBuilderDraft.replace(group, List.of(0),
                ModelBuilderDraft.attribute(group.children().getFirst(), "sharing", "shared"));
        assertEquals(2, initial.withDefinition(shared).build(true).artifact().state().schema().entries().size());
        var first = group.children().getFirst().children().getFirst().children().getFirst();
        var incompatible = ModelBuilderDraft.replace(group, List.of(0, 0, 0),
                ModelBuilderDraft.attribute(first, "outFeatures", "16"));
        var failure = assertThrows(IllegalArgumentException.class, () -> initial.withDefinition(incompatible).build(true));
        assertTrue(failure.getMessage().contains("Repeat stack"));
        assertTrue(failure.getMessage().contains("takes [FLOAT32 Shape[1, 32]]"));
        assertTrue(failure.getMessage().contains("returns [FLOAT32 Shape[1, 16]]"));
    }

    private static ModelStructure chain() {
        var root = ModelRevision.create(List.of(INPUT), PrecisionPolicy.FLOAT32).definition();
        root = ModelBuilderDraft.append(root, ModelBuilderDraft.node("head", "Linear", INPUT));
        root = ModelBuilderDraft.append(root, ModelBuilderDraft.node("activation", "ReLU", INPUT));
        return ModelBuilderDraft.append(root, ModelBuilderDraft.node("tail", "Tanh", INPUT));
    }
}
