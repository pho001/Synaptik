package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ModelBuilderDraftTest {
    private static final PrecisionPolicy PRECISION = PrecisionPolicy.FLOAT32;
    private static final TensorDescriptor INPUT = descriptor(DataType.FLOAT32, 1, 32);
    @TempDir Path directory;

    @Test void insertionTargetsASecondInputOrASpecificPublishedOutput() throws Exception {
        var tensor = descriptor(DataType.FLOAT32, 2);
        var revision = ModelRevision.createNative(List.of(tensor, tensor), PRECISION);
        var left = input(revision, 0);
        var right = input(revision, 1);
        revision = revision.withBlock("divide", layer("Divide", "divide", tensor, tensor), List.of(left, right));
        var divide = revision.definition().children().getFirst();
        var absolute = Model.builder().inputExact(tensor).named("absolute").then(value -> value.abs()).build();
        revision = revision.withPublication(0, divide.anchor().orElseThrow())
                .withPublication(1, divide.anchor().orElseThrow())
                .withBlockBeforeUse(divide.useId().orElseThrow(), 1, "absolute", absolute, 0, List.of())
                .withBlockAtPublication(1, "positive", layer("ReLU", "positive", tensor), 0, List.of());
        var results = infer(revision, tensor, new float[]{-8, 9}, new float[]{4, -3});
        assertArrayEquals(new float[]{-2, 3}, results.getFirst().toFloatArray());
        assertArrayEquals(new float[]{0, 3}, results.getLast().toFloatArray());
    }

    @Test void orderedArithmeticRunsWithTheConnectedOperandOrder() throws Exception {
        var tensor = descriptor(DataType.FLOAT32, 2);
        var revision = ModelRevision.createNative(List.of(tensor, tensor), PRECISION);
        var left = input(revision, 0);
        var right = input(revision, 1);
        revision = revision.withBlockAtPublication(0, "difference", layer("Subtract", "difference", tensor, tensor), 0, List.of(right))
                .withBlockAtPublication(1, "quotient", layer("Divide", "quotient", tensor, tensor), 0, List.of(left));
        var values = infer(revision, tensor, new float[]{8, 9}, new float[]{2, 3});
        assertArrayEquals(new float[]{6, 6}, values.getFirst().toFloatArray());
        assertArrayEquals(new float[]{.25f, 1f / 3}, values.getLast().toFloatArray(), 1e-6f);
    }

    @Test void everyCatalogEntryProvidesAnAuthoredDefinition() {
        assertAll(BuilderLayerCatalog.kinds().stream().map(kind -> () -> {
            var descriptor = fixtureInput(kind);
            var inputs = new ArrayList<>(List.of(descriptor));
            switch (kind) {
                case "RNNCell", "GRUCell" -> inputs.add(INPUT);
                case "LSTMCell" -> inputs.addAll(List.of(INPUT, INPUT));
                case "gather", "gatherElements", "gatherNd" -> inputs.add(descriptor(DataType.INT64, 1, 1));
                case "RNNScan", "GRUScan", "LSTMScan" -> inputs.add(descriptor(DataType.INT64, 3));
                case "CrossAttention" -> inputs.addAll(List.of(descriptor, descriptor));
                case "TransformerDecoder" -> inputs.add(descriptor);
                case "Add", "Subtract", "Multiply", "Divide", "Concat", "Stack" -> inputs.add(descriptor);
                default -> { }
            }
            var block = NativeBuilderLayers.build(kind, "block", inputs, PRECISION);
            var artifact = ModelPreparation.inference(block, block.initialState());
            var revision = ModelRevision.open(artifact);
            assertEquals(inputs, revision.definition().layer().inputs(), kind);
            assertEquals(block.outputDescriptors(), revision.definition().layer().outputs(), kind);
            assertTrue(revision.authoredSource().isPresent(), kind);
        }));
    }

    @Test void groupRejectsIntermediateValuesUsedElsewhereAndDisconnectedChains() {
        var revision = chain(32);
        var children = revision.definition().children();
        var uses = firstTwoUses(revision);
        var withBranch = revision.withOutput("intermediate", children.getFirst().anchor().orElseThrow());
        var failure = assertThrows(IllegalArgumentException.class, () -> group(withBranch, uses, false));
        assertTrue(failure.getMessage().contains("intermediate result"));
        var disconnected = revision.withOperand(uses.getLast(), 0, input(revision, 0));
        assertThrows(IllegalArgumentException.class, () -> group(disconnected, uses, false));
    }

    @Test void frameworkPreflightChecksTheShapeOfTheWholeGroupAndRespectsSharedWeights() {
        var revision = chain(32);
        var uses = firstTwoUses(revision);
        assertEquals(4, group(revision, uses, false).build(true).artifact().state().schema().entries().size());
        assertEquals(2, group(revision, uses, true).build(true).artifact().state().schema().entries().size());
        var incompatible = chain(16);
        var failure = assertThrows(IllegalArgumentException.class, () -> group(incompatible, firstTwoUses(incompatible), false));
        assertTrue(failure.getMessage().contains("same logical descriptor"));
    }

    private List<HostValue> infer(ModelRevision revision, TensorDescriptor tensor, float[] left, float[] right) throws Exception {
        Path file = directory.resolve("arithmetic.synmodel");
        Artifacts.save(file, revision.build(true).artifact());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var inference = Execution.on(runtime).load(file).compileInference()) {
            return inference.run(List.of(HostValue.floats(tensor.shape(), left), HostValue.floats(tensor.shape(), right)));
        }
    }

    private static ModelStructure.Anchor input(ModelRevision revision, int index) {
        var source = revision.authoredSource().orElseThrow();
        return new ModelStructure.Anchor(List.of(), source.graph().inputs().get(source.inputs().get(index).graphInputIndex()));
    }

    private static Model layer(String kind, String name, TensorDescriptor... inputs) {
        return NativeBuilderLayers.build(kind, name, List.of(inputs), PRECISION);
    }

    private static ModelRevision chain(int width) {
        var output = descriptor(DataType.FLOAT32, 1, width);
        return ModelRevision.createNative(List.of(INPUT), PRECISION)
                .withBlockAtPublication(0, "head", Model.builder().inputExact(INPUT).named("head").linear(width).build(), 0, List.of())
                .withBlockAtPublication(0, "activation", layer("ReLU", "activation", output), 0, List.of());
    }

    private static List<UUID> firstTwoUses(ModelRevision revision) {
        return revision.definition().children().stream().limit(2).map(use -> use.useId().orElseThrow()).toList();
    }

    private static ModelRevision group(ModelRevision revision, List<UUID> uses, boolean shared) {
        return revision.withRepeatedUses(uses, "stack", new ModelRevision.RepeatSettings(2, shared));
    }

    private static TensorDescriptor fixtureInput(String kind) {
        if (kind.endsWith("1d")) return descriptor(DataType.FLOAT32, 1, 4, 8);
        if (kind.endsWith("2d")) return descriptor(DataType.FLOAT32, 1, 4, 8, 8);
        if (kind.endsWith("3d")) return descriptor(DataType.FLOAT32, 1, 4, 8, 8, 8);
        return switch (kind) {
            case "Embedding", "OneHot" -> descriptor(DataType.INT64, 1, 4);
            case "BatchNorm" -> descriptor(DataType.FLOAT32, 2, 4);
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
}
