package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.LegacyV22Fixture;
import io.github.pho001.synaptik.artifact.internal.RevisionCapture;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.LegacyModelTrace;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.UnaryOperator;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class ModelRevisionTest {
    private static final TensorDescriptor INPUT = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
    @TempDir Path directory;

    @Test void opensTwoAuthoredDropoutsAndEditsOnlyOneWithoutResettingTheirState() throws IOException {
        var model = Model.builder().input(INPUT).named("projection").linear(4)
                .named("first").dropout(.25).named("second").dropout(.125).build();
        var values = new HashMap<String, byte[]>();
        var initial = model.initialState();
        for (var entry : model.schema().entries())
            values.put(entry.name(), initial.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        values.put("first/rng", rngBytes(42, 7));
        values.put("second/rng", rngBytes(99, 11));
        var snapshot = StateSnapshot.of(model.schema(), values);
        var objective = new ModelPreparation.Objective(0, INPUT, (prediction, target) -> {
            var error = prediction.sub(target);
            return error.mul(error).mean();
        }, Map.of());
        var artifact = ModelPreparation.training(model, snapshot, objective, Optional.empty(),
                new Sgd(.03125), false, Optional.empty());
        var named = artifact.program().withPortNames(List.of("features"), List.of("prediction"));
        assertEquals(artifact.program().phaseOrigins(), named.phaseOrigins());
        var path = directory.resolve("authored-dropout.synmodel");
        Artifacts.save(path, new ModelArtifact(named, artifact.state()));
        var saved = Artifacts.load(path);
        assertTrue(saved.program().structure().isEmpty());

        var revision = ModelRevision.open(saved);
        var unchanged = revision.build(true);
        assertSame(saved, unchanged.artifact());
        var initialModel = unchanged.model().orElseThrow();
        assertEquals(saved.program().source(), initialModel.source());
        assertEquals(.25, trainingDropout(initialModel, "first/rng").probability());
        assertEquals(.125, trainingDropout(initialModel, "second/rng").probability());

        var root = revision.definition();
        var uses = new ArrayList<>(root.children());
        var first = uses.get(1);
        var second = uses.get(2);
        assertNotEquals(first.useId().orElseThrow(), second.useId().orElseThrow());
        var layer = second.layer();
        uses.set(2, new ModelStructure(new LayerInfo("renamed", layer.kind(), layer.inputs(), layer.outputs(),
                layer.stateNames()), second.children(), second.attributes(), second.useId(), second.stateUses(), second.anchor()));
        var rename = new ModelStructure(root.layer(), uses, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var presentation = revision.withDefinition(rename).build(true).artifact();
        assertSame(saved.state(), presentation.state());
        assertEquals(saved.program().phaseOrigins(), presentation.program().phaseOrigins());
        assertEquals(saved.program().training(), presentation.program().training());
        var renamed = ModelRevision.open(presentation).definition().children().get(2);
        assertEquals("renamed", renamed.layer().name());
        assertEquals(second.useId(), renamed.useId());

        uses.set(2, second);
        var options = new HashMap<>(first.attributes());
        options.put("probability", "0.5");
        uses.set(1, new ModelStructure(first.layer(), first.children(), options,
                first.useId(), first.stateUses(), first.anchor()));
        var draft = new ModelStructure(root.layer(), uses, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var edited = revision.withDefinition(draft).build(true);
        assertEquals(saved.program().inference(), edited.artifact().program().inference());
        assertNotEquals(saved.program().phaseOrigins().orElseThrow().inference(),
                edited.artifact().program().phaseOrigins().orElseThrow().inference());
        assertTrue(edited.artifact().program().training().isEmpty());
        assertEquals(model.schema().entries(), edited.retained());
        assertTrue(edited.initialized().isEmpty());

        var destination = directory.resolve("edited-dropout.synmodel");
        Artifacts.save(destination, edited.artifact());
        var reopened = ModelRevision.open(Artifacts.load(destination)).build(true);
        assertEquals(List.of("features"), reopened.artifact().program().inputNames());
        assertEquals(List.of("prediction"), reopened.artifact().program().outputNames());
        var replay = reopened.model().orElseThrow();
        assertEquals(.5, trainingDropout(replay, "first/rng").probability());
        assertEquals(.125, trainingDropout(replay, "second/rng").probability());
        var replayedState = replay.initialState();
        assertEquals(-1, snapshot.data("first/rng").mismatch(replayedState.data("first/rng")));
        assertEquals(-1, snapshot.data("second/rng").mismatch(replayedState.data("second/rng")));
        for (String name : model.parameters())
            assertEquals(-1, snapshot.data(name).mismatch(replayedState.data(name)));
    }

    @Test void retainsAuthoredRngWhenDroppingTrainingAndEvaluation() throws IOException {
        var model = Model.builder().input(INPUT).named("projection").linear(4)
                .named("gate").dropout(.25).build();
        var rng = rngBytes(42, 7);
        var state = model.initialState(Map.of("gate/rng", rng));
        var objective = new ModelPreparation.Objective(0, INPUT, (prediction, target) -> prediction.sub(target).mean(),
                Map.of());
        var evaluation = new ModelPreparation.Evaluation(0, INPUT,
                Map.of("error", (prediction, target) -> MetricValue.mean(prediction.sub(target).abs())));
        var artifact = ModelPreparation.training(model, state, objective, Optional.of(evaluation),
                new Sgd(.03125), false, Optional.empty());
        var source = directory.resolve("evaluated.synmodel");
        Artifacts.save(source, artifact);
        var deployment = Artifacts.load(source).inferenceOnly();
        assertTrue(deployment.program().training().isEmpty());
        assertTrue(deployment.program().evaluation().isEmpty());

        var path = directory.resolve("pruned-inference.synmodel");
        Artifacts.save(path, deployment);
        var built = ModelRevision.open(Artifacts.load(path)).build(true);
        var replay = built.model().orElseThrow();

        assertEquals(List.of("input"), built.artifact().program().inputNames());
        assertArrayEquals(rng, replay.initialState().data("gate/rng").toArray(ValueLayout.JAVA_BYTE));
        var readOnly = replay.forward(List.of(Tensor.input(INPUT)), ForwardMode.INFERENCE);
        assertTrue(readOnly.updates().isEmpty());
        assertEquals(.25, trainingDropout(replay, "gate/rng").probability());
    }

    @Test void editsDropoutInsideScanWithoutReplacingItsAdvancedCursor() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 4));
        var step = Model.builder().inputExact(INPUT).named("drop").dropout(0).build();
        var model = ControlFlow.scan("frames", step, 0, List.of(input), 0, false);
        var slot = "frames/step/drop/rng";
        var cursor = rngBytes(42, 17);
        var initial = model.initialState(Map.of(slot, cursor));
        var path = directory.resolve("scan-dropout-edit.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, initial));
        var revision = ModelRevision.open(Artifacts.load(path));
        var root = revision.definition();
        var before = scanDropout(root);
        assertFalse(before.anchor().orElseThrow().region().isEmpty());
        var layer = root.layer();
        var renamed = new ModelStructure(new LayerInfo("renamed", layer.kind(), layer.inputs(), layer.outputs(),
                layer.stateNames()), root.children(), root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var presentation = revision.withDefinition(renamed).build(true).artifact();
        assertEquals("renamed", ModelRevision.open(presentation).definition().layer().name());
        assertSame(revision.build(true).artifact().state(), presentation.state());

        var edited = revision.withDropoutProbability(before.useId().orElseThrow(), .5).build(true).artifact();
        Artifacts.save(path, edited);
        var reopened = Artifacts.load(path);
        var after = scanDropout(ModelRevision.open(reopened).definition());
        assertEquals(before.useId(), after.useId());
        assertEquals(before.anchor().orElseThrow().region(), after.anchor().orElseThrow().region());
        assertEquals("0.5", after.attributes().get("probability"));
        assertArrayEquals(cursor, reopened.state().data(slot).toArray(ValueLayout.JAVA_BYTE));
    }

    @Test void refusesGroupNormEditWhenAnotherUseConsumesItsDenominator() {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2, 2)
                .named("group").groupNorm(1, .125).named("observer").identity().build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var use = revision.definition().children().getFirst();
        var observer = revision.definition().children().getLast();
        var graph = revision.authoredSource().orElseThrow().graph();
        var denominator = graph.nodes().stream().filter(node -> node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Sqrt).findFirst().orElseThrow().outputs().getFirst();
        var linked = revision.withOperand(observer.useId().orElseThrow(), 0, new ModelStructure.Anchor(List.of(), denominator));
        double sameFloat = Math.nextUp(.125);
        var rounded = linked.withNormalizationEpsilon(use.useId().orElseThrow(), sameFloat).build(true).artifact();
        assertEquals(Double.toString(sameFloat), ModelRevision.open(rounded).definition().children().getFirst().attributes().get("epsilon"));
        assertEquals(linked.build(true).artifact().program().inference(), rounded.program().inference());
        var error = assertThrows(IllegalArgumentException.class,
                () -> linked.withNormalizationEpsilon(use.useId().orElseThrow(), .5));
        assertTrue(error.getMessage().contains("independently observed"));
    }

    @Test void rebuildsBuiltInOnesBiasWhileKeepingCustomNormalizationBiasSnapshot() throws IOException {
        for (boolean custom : new boolean[]{false, true}) {
            var model = Model.builder().input(INPUT).biases(custom ? Initializers.constant(2) : Initializers.ones())
                    .named("norm").layerNorm(Shape.of(4)).build();
            var path = directory.resolve("norm-ones-" + custom + ".synmodel");
            var snapshot = model.initialState();
            Artifacts.save(path, ModelPreparation.inference(model, snapshot));
            var revision = ModelRevision.open(Artifacts.load(path));
            assertEquals(-1, snapshot.data("norm/bias").mismatch(revision.build(true).artifact().state().data("norm/bias")));
            if (custom) {
                var error = assertThrows(IllegalArgumentException.class, () -> revision.build(false));
                assertTrue(error.getMessage().contains("norm/bias"));
            } else {
                assertEquals(-1, snapshot.data("norm/bias").mismatch(revision.build(false).artifact().state().data("norm/bias")));
            }
        }
    }

    private static ModelStructure scanDropout(ModelStructure root) {
        return root.children().stream().flatMap(child -> child.children().stream())
                .filter(use -> use.layer().kind().equals("Dropout")).findFirst().orElseThrow();
    }

    private static StructuredOperation.Dropout trainingDropout(Model model, String rng) {
        var x = Tensor.input(INPUT);
        var forward = model.forward(List.of(x), ForwardMode.TRAINING);
        return (StructuredOperation.Dropout) forward.updates().get(rng).provenance().orElseThrow().producer().operation();
    }

    private static byte[] rngBytes(long seed, long counter) {
        return ByteBuffer.allocate(16).order(ByteOrder.nativeOrder()).putLong(seed).putLong(counter).array();
    }

    @Test void legacySoftplusOpensAsEditableLayersAndRebuildsWithCurrentGraph() throws IOException {
        var path = directory.resolve("old.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/nn-softplus.synmodel")) {
            Files.copy(fixture, path);
        }
        var saved = ArtifactMigration.load(path);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var activation = root.children().getLast();
        var smooth = activation.layer();
        assertEquals("smooth", smooth.name());
        assertEquals("softplus", smooth.kind());

        var renamed = new LayerInfo("renamed", smooth.kind(), smooth.inputs(), smooth.outputs(), smooth.stateNames());
        var edited = new ModelStructure(root.layer(), List.of(root.children().getFirst(),
                new ModelStructure(renamed, activation.children(), activation.attributes())), root.attributes());
        var rebuilt = revision.withDefinition(edited).build(true).artifact();
        var current = Model.builder().input(INPUT).named("projection").linear(4).named("renamed").softplus().build();
        assertNotEquals(saved.program().inference(), rebuilt.program().inference());
        assertEquals(artifact(current).program().inference(), rebuilt.program().inference());
        for (String name : current.parameters())
            assertEquals(-1, saved.state().data(name).mismatch(rebuilt.state().data(name)));
        var reopened = ModelRevision.open(rebuilt);
        assertEquals("", reopened.importDiagnostic());
        assertEquals(renamed, reopened.definition().children().getLast().layer());

        var other = Model.builder().input(INPUT).named("projection").linear(4).named("renamed").relu().build();
        var mislabeled = artifact(other.withInspection(current.layers(), current.structure()));
        assertEquals("Captured", ModelRevision.open(mislabeled).definition().layer().kind());
    }

    @Test void sdkCaptureKeepsExplicitMixedPrecisionInInferenceAndTrainingArchives() throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, scalar)));
        var model = Model.define(PrecisionPolicy.MIXED_BFLOAT16, List.of(scalar), schema,
                Map.of("weight", Tensor.input(scalar)),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("weight"))));
        var state = StateSnapshot.of(schema, Map.of("weight", new byte[Float.BYTES]));
        var inference = ModelPreparation.inference(model, state);
        var objective = new ModelPreparation.Objective(0, scalar, Tensor::sub, Map.of());
        var training = ModelPreparation.training(model, state, objective, Optional.empty(), new Sgd(.125),
                false, Optional.empty());
        assertTrue(training.program().training().isPresent());
        var artifacts = List.of(inference, training, training.inferenceOnly());
        for (int i = 0; i < artifacts.size(); i++) {
            var path = directory.resolve("mixed-captured-" + i + ".synmodel");
            Artifacts.save(path, artifacts.get(i));
            var revision = ModelRevision.open(Artifacts.load(path));
            assertTrue(revision.authoredSource().isEmpty());
            assertEquals(List.of(scalar), revision.definition().layer().inputs());
            assertEquals("MIXED_BFLOAT16", revision.definition().attributes().get("precision"));
        }
    }

    @Test void reopeningAndRepublishingCapturedV22KeepsItsDeclaredPrecision() throws IOException {
        var base = artifact(Model.builder().input(INPUT).identity().build());
        var graph = base.program().inference();
        var layer = new LayerInfo("captured", "Captured", List.of(INPUT), List.of(INPUT), List.of());
        var tree = new ModelStructure(layer, List.of(), Map.of("precision", "MIXED_BFLOAT16", "output/0", "captured:0"));
        var description = new ModelMetadata("third-party", "", "", "", 0, "",
                Map.of("synaptik.captured.precision", "FLOAT64", "purpose", "demo"), "", Map.of());
        var withoutLegacy = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()).withMetadata(description),
                base.state());
        var ordinaryPath = directory.resolve("plain-v23.synmodel");
        Artifacts.save(ordinaryPath, withoutLegacy);
        var ordinary = Artifacts.load(ordinaryPath);
        assertEquals("FLOAT32", ModelRevision.open(ordinary).definition().attributes().get("precision"));
        assertEquals(description, ordinary.program().metadata().orElseThrow());

        var archived = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(),
                Optional.empty(), Optional.of(tree)).withMetadata(description), base.state());
        var first = directory.resolve("captured-v22.synmodel");
        var historical = ModelRevision.open(roundTripLegacy(first, archived));
        assertEquals("MIXED_BFLOAT16", historical.definition().attributes().get("precision"));

        var converted = directory.resolve("captured-v23.synmodel");
        ArtifactMigration.migrate(first, converted);
        var current = Artifacts.load(converted);
        assertTrue(current.program().structure().isEmpty());
        assertTrue(current.program().source().isEmpty());
        assertEquals(description, current.program().metadata().orElseThrow());
        var revision = ModelRevision.open(current);
        assertEquals("MIXED_BFLOAT16", revision.definition().attributes().get("precision"));

        var copy = directory.resolve("republished.synmodel");
        Artifacts.save(copy, revision.build(true).artifact());
        var republished = Artifacts.load(copy);
        assertTrue(republished.program().structure().isEmpty());
        assertEquals(description, republished.program().metadata().orElseThrow());
        assertEquals(graph, republished.program().inference());
        var reopened = ModelRevision.open(republished);
        assertEquals("MIXED_BFLOAT16", reopened.definition().attributes().get("precision"));

        var copiedMetadata = ordinary.program().withMetadata(republished.program().metadata().orElseThrow());
        var unrelated = directory.resolve("unrelated-v23.synmodel");
        Artifacts.save(unrelated, new ModelArtifact(copiedMetadata, ordinary.state()));
        var copyProgram = Artifacts.load(unrelated);
        assertEquals(description, copyProgram.program().metadata().orElseThrow());
        assertEquals("FLOAT32", ModelRevision.open(copyProgram).definition().attributes().get("precision"));

        var rebuiltProgram = new ModelProgram(ordinary.program().inference(), Optional.empty(), Map.of(), Optional.empty(),
                Optional.empty(), Optional.empty(), republished.program().metadata());
        var rebuilt = directory.resolve("directly-constructed-v23.synmodel");
        Artifacts.save(rebuilt, new ModelArtifact(rebuiltProgram, ordinary.state()));
        var rebuiltArchive = Artifacts.load(rebuilt);
        assertEquals(description, rebuiltArchive.program().metadata().orElseThrow());
        assertEquals("FLOAT32", ModelRevision.open(rebuiltArchive).definition().attributes().get("precision"));

        var attached = new ModelMetadata("renamed-description", "", "", "", 0, "", Map.of("user", "value"), "", Map.of());
        var replacedMetadata = republished.program().withMetadata(attached)
                .withPortNames(List.of("features"), List.of("score"));
        var reDescribed = directory.resolve("new-description-v23.synmodel");
        Artifacts.save(reDescribed, new ModelArtifact(replacedMetadata, republished.state()));
        var newDescription = Artifacts.load(reDescribed);
        assertEquals(attached, newDescription.program().metadata().orElseThrow());
        assertEquals(List.of("features"), newDescription.program().inputNames());
        assertEquals(List.of("score"), newDescription.program().outputNames());
        assertEquals("MIXED_BFLOAT16", ModelRevision.open(newDescription).definition().attributes().get("precision"));
    }

    @Test void legacyWhileWithReadOnlyRngReopensAsEditableLayers() throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var inputs = List.of(scalar);
        var bool = List.of(new TensorDescriptor(DataType.BOOL, Shape.scalar()));
        var rngName = "loop/body/drop/rng";
        var rng = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var schema = new StateSchema(List.of(new StateEntry(rngName, StateRole.RNG, rng)));
        var snapshot = StateSnapshot.of(schema, Map.of(rngName, rngBytes(42, 7)));

        // The pre-authored inference loop had just the public carry. The dropout was
        // an identity in the body and its RNG stayed in the read-only region signature.
        var predicate = Tensor.input(scalar);
        var carry = Tensor.input(scalar);
        var condition = new FunctionBody(List.of(predicate, Tensor.input(rng)), List.of(predicate.cast(DataType.BOOL)));
        var body = new FunctionBody(List.of(carry, Tensor.input(rng)), List.of(carry));
        var model = Model.define(PrecisionPolicy.FLOAT32, inputs, schema, Map.of(rngName, Tensor.input(rng)), snapshot,
                (values, state, mode) -> ForwardResult.of(While.apply(values, List.of(state.get(rngName)), condition, body)));

        var cast = new ModelStructure(new LayerInfo("loop/condition/cast", "cast", inputs, bool, List.of()), List.of(),
                Map.of("targetType", "BOOL"));
        var drop = new ModelStructure(new LayerInfo("loop/body/drop", "Dropout", inputs, inputs, List.of(rngName)), List.of(),
                Map.of("probability", "0.5"));
        var check = new ModelStructure(new LayerInfo("loop/condition/model", "Sequential", inputs, bool, List.of()),
                List.of(cast), Map.of("exactInput", "true"));
        var step = new ModelStructure(new LayerInfo("loop/body/model", "Sequential", inputs, inputs, List.of(rngName)),
                List.of(drop), Map.of("exactInput", "true"));
        var loop = new LayerInfo("loop", "While", inputs, inputs, List.of(rngName));
        var structure = new ModelStructure(loop, List.of(check, step), Map.of("carryCount", "1"));
        var path = directory.resolve("legacy-while-dropout.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(path, artifact(model.withInspection(List.of(loop), structure))));
        assertEquals("While", revision.definition().layer().kind(), revision.importDiagnostic());
        assertTrue(revision.authoredSource().isEmpty());
        var rebuilt = revision.build(true);
        assertEquals(inputs, rebuilt.model().orElseThrow().outputDescriptors());
        assertEquals(-1, snapshot.data(rngName).mismatch(rebuilt.artifact().state().data(rngName)));
        var reopened = ModelRevision.open(roundTripRebuilt(path, rebuilt.artifact()));
        assertEquals("While", reopened.definition().layer().kind(), reopened.importDiagnostic());
    }

    @Test void legacyFluentWhileRestoresDropoutAtTheNativeStatePath() throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var rng = new TensorDescriptor(DataType.INT64, Shape.of(2));
        String rngName = "loop/body/drop/rng";
        var schema = new StateSchema(List.of(new StateEntry(rngName, StateRole.RNG, rng)));
        var snapshot = StateSnapshot.of(schema, Map.of(rngName, rngBytes(42, 7)));
        var condition = Model.builder().inputExact(scalar).named("cast").cast(DataType.BOOL).build();
        var body = Model.builder().inputExact(scalar).named("drop").dropout(.5).build();
        var baseline = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.WHILE, () -> Model.builder()
                .inputExact(scalar).whileLoop("loop", 1, condition, body).initialState(snapshot).build());
        var path = directory.resolve("legacy-fluent-while-dropout.synmodel");
        var saved = roundTripLegacy(path, artifact(baseline));
        assertEquals(schema, saved.state().schema());
        var graph = saved.program().inference().graph().graph();
        var call = graph.nodes().getLast();
        var loop = assertInstanceOf(GraphOperation.While.class, call.operation());
        assertEquals(1, loop.carryCount());
        assertEquals(graph.inputs(), call.inputs());
        assertEquals(1, loop.body().results().size());

        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        assertTrue(revision.authoredSource().isEmpty());
        assertEquals("Sequential", revision.definition().layer().kind());
        assertEquals("loop", revision.definition().children().getFirst().layer().name());
        var rebuilt = revision.build(true);
        assertEquals(schema, rebuilt.artifact().state().schema());
        assertEquals(-1, snapshot.data(rngName).mismatch(rebuilt.artifact().state().data(rngName)));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void legacyProjectedWhileRestoresItsSelectedCarryAndNamedSide(boolean scoped) throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var ids = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var bool = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var tuple = List.of(scalar, ids);
        var schema = new StateSchema(List.of());
        var cast = new ModelStructure(new LayerInfo("cast", "cast", List.of(scalar), List.of(bool), List.of()),
                List.of(), Map.of("targetType", "BOOL", "input/0", "in:0"));
        var condition = Model.define(PrecisionPolicy.FLOAT32, tuple, schema, Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst().cast(DataType.BOOL)))
                .withInspection(List.of(cast.layer()), new ModelStructure(
                        new LayerInfo("check", "Wired", tuple, List.of(bool), List.of()), List.of(cast),
                        Map.of("output/0", "out:0:cast")));
        var body = Model.define(PrecisionPolicy.FLOAT32, tuple, schema, Map.of(),
                (values, state, mode) -> ForwardResult.of(values))
                .withInspection(List.of(), new ModelStructure(new LayerInfo("step", "Wired", tuple, tuple, List.of()),
                        List.of(), Map.of("output/0", "in:0", "output/1", "in:1")));
        var baseline = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.WHILE, () -> {
            var builder = Model.builder().inputExact(scalar).input("other", ids).input("side", ids);
            return (scoped ? builder.then("use", ControlFlow.whileLoop("loop", 2, condition, body), 1, "side")
                    : builder.whileLoop("loop", 2, condition, body, 1, "side")).build();
        });
        var path = directory.resolve("legacy-projected-while.synmodel");
        var saved = roundTripLegacy(path, artifact(baseline));
        var graph = saved.program().inference().graph().graph();
        var call = graph.nodes().getLast();
        var loop = assertInstanceOf(GraphOperation.While.class, call.operation());
        assertEquals(2, loop.carryCount());
        assertEquals(List.of(graph.inputs().getFirst(), graph.inputs().get(2)), call.inputs());
        assertEquals(List.of(call.outputs().get(1)), graph.outputs());

        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        assertTrue(revision.authoredSource().isEmpty());
        var rebuilt = revision.build(true);
        var projection = rebuilt.model().orElseThrow().structure().children().getFirst();
        assertEquals("Projection", projection.layer().kind());
        assertEquals(scoped ? "use" : "loop", projection.layer().name());
        assertEquals("1", projection.attributes().get("outputIndex"));
        var declaration = projection.children().getFirst();
        assertEquals("While", declaration.layer().kind());
        assertEquals(scoped ? "use/loop" : "loop", declaration.layer().name());
        assertEquals("side", declaration.attributes().get("input/1"));
        assertEquals(List.of(ids), projection.layer().outputs());
    }

    @Test void legacyWhileWithAnAuthoredConditionalReopensAsEditableLayers() throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var bool = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var rng = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var rngName = "loop/body/choice/false/drop/rng";
        var condition = Model.builder().inputExact(scalar).named("cast").cast(DataType.BOOL).build();
        var positive = Model.builder().inputExact(scalar).named("relu").relu().build();
        var negative = Model.builder().inputExact(scalar).named("drop").dropout(.5).build();
        var body = ControlFlow.conditional("choice", condition, positive, negative);
        assertTrue(body.source().isPresent());

        // The original outer While invoked its body model in inference mode, without authoring the loop.
        var baseline = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.WHILE,
                () -> ControlFlow.whileLoop("loop", 1, condition, body));
        assertTrue(baseline.source().isEmpty());
        var path = directory.resolve("legacy-while-authored-if.synmodel");
        var saved = roundTripLegacy(path, artifact(baseline));
        assertEquals(List.of(new StateEntry(rngName, StateRole.RNG, rng)), saved.state().schema().entries());

        var graph = saved.program().inference().graph().graph();
        var loop = assertInstanceOf(GraphOperation.While.class, graph.nodes().getLast().operation());
        assertEquals(1, loop.carryCount());
        for (var region : List.of(loop.condition(), loop.body())) {
            var local = region.graph();
            assertEquals(List.of(scalar, rng), local.inputs().stream()
                    .map(id -> local.value(id).descriptor()).toList());
            assertEquals(1, region.results().size());
        }
        var branch = assertInstanceOf(GraphOperation.If.class, loop.body().graph().nodes().getLast().operation());
        for (var region : List.of(branch.whenTrue(), branch.whenFalse())) {
            var local = region.graph();
            assertEquals(List.of(scalar, rng, bool), local.inputs().stream()
                    .map(id -> local.value(id).descriptor()).toList());
            assertEquals(List.of(scalar, rng), region.results().stream()
                    .map(id -> local.value(id).descriptor()).toList());
        }

        var current = ControlFlow.whileLoop("loop", 1, condition, body);
        assertFalse(RevisionCapture.matches(current, saved.program().inference()));
        var revision = ModelRevision.open(saved);
        assertEquals("While", revision.definition().layer().kind(), revision.importDiagnostic());
        assertEquals("Conditional", revision.definition().children().getLast().layer().kind());
        assertTrue(revision.authoredSource().isEmpty());
        var rebuilt = revision.build(true);
        assertEquals(List.of(scalar), rebuilt.model().orElseThrow().outputDescriptors());
        assertEquals(-1, saved.state().data(rngName).mismatch(rebuilt.artifact().state().data(rngName)));
    }

    @Test void legacyFluentScanRestoresDropoutAtTheNativeStatePath() throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var sequence = new TensorDescriptor(DataType.FLOAT32, Shape.of(3));
        var rng = new TensorDescriptor(DataType.INT64, Shape.of(2));
        String rngName = "scan/step/drop/rng";
        var schema = new StateSchema(List.of(new StateEntry(rngName, StateRole.RNG, rng)));
        var snapshot = StateSnapshot.of(schema, Map.of(rngName, rngBytes(42, 7)));
        var step = Model.builder().inputExact(scalar).named("drop").dropout(.5).build();
        var savedBaseline = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.SCAN, () -> {
            var baseline = Model.builder().inputExact(sequence).scan("scan", step).initialState(snapshot).build();
            assertTrue(baseline.source().isEmpty());
            return artifact(baseline);
        });
        var path = directory.resolve("legacy-fluent-scan-dropout.synmodel");
        var saved = roundTripLegacy(path, savedBaseline);
        assertEquals(schema, saved.state().schema());
        var graph = saved.program().inference().graph().graph();
        var call = graph.nodes().getLast();
        var scan = assertInstanceOf(GraphOperation.Scan.class, call.operation());
        assertEquals(0, scan.carryCount());
        assertEquals(1, scan.sequenceCount());
        assertEquals(1, scan.invariantCount());
        assertEquals(graph.inputs(), call.inputs());
        assertEquals(1, scan.body().results().size());

        var current = Model.builder().inputExact(sequence).scan("scan", step).initialState(snapshot).build();
        assertFalse(RevisionCapture.matches(current, saved.program().inference()));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        assertTrue(revision.authoredSource().isEmpty());
        assertEquals("Sequential", revision.definition().layer().kind());
        assertEquals("scan", revision.definition().children().getFirst().layer().name());
        var rebuilt = revision.build(true);
        assertEquals(schema, rebuilt.artifact().state().schema());
        assertEquals(-1, snapshot.data(rngName).mismatch(rebuilt.artifact().state().data(rngName)));
        var reopened = ModelRevision.open(roundTripRebuilt(path, rebuilt.artifact()));
        assertEquals("", reopened.importDiagnostic());
        assertEquals("Scan", reopened.definition().children().getFirst().layer().kind());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void legacyProjectedScanRestoresItsSelectedEmissionAndNamedSequence(boolean scoped) throws IOException {
        var carry = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var slice = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var sequence = new TensorDescriptor(DataType.INT64, Shape.of(2, 3));
        var emission = new TensorDescriptor(DataType.INT64, Shape.of(3, 2));
        var tuple = List.of(carry, slice);
        var step = Model.define(PrecisionPolicy.FLOAT32, tuple, new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values))
                .withInspection(List.of(), new ModelStructure(new LayerInfo("step", "Wired", tuple, tuple, List.of()),
                        List.of(), Map.of("output/0", "in:0", "output/1", "in:1")));
        var savedBaseline = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.SCAN, () -> {
            var builder = Model.builder().inputExact(carry).input("unused", sequence).input("side", sequence);
            var baseline = (scoped
                    ? builder.then("use", ControlFlow.scan("loop", step, 1, List.of(sequence), -1, true), 1, "side")
                    : builder.scan("loop", step, 1, 1, -1, true, 1, "side")).build();
            assertTrue(baseline.source().isEmpty());
            return artifact(baseline);
        });
        var path = directory.resolve("legacy-projected-scan.synmodel");
        var saved = roundTripLegacy(path, savedBaseline);
        var graph = saved.program().inference().graph().graph();
        var call = graph.nodes().getLast();
        var scan = assertInstanceOf(GraphOperation.Scan.class, call.operation());
        assertEquals(1, scan.carryCount());
        assertEquals(1, scan.emissionCount());
        assertTrue(scan.reverse());
        var permutation = graph.nodes().get(graph.nodes().size() - 2);
        assertEquals(List.of(graph.inputs().get(2)), permutation.inputs());
        assertEquals(List.of(graph.inputs().getFirst(), permutation.outputs().getFirst()), call.inputs());
        assertEquals(List.of(call.outputs().get(1)), graph.outputs());

        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        assertTrue(revision.authoredSource().isEmpty());
        var rebuilt = revision.build(true);
        var projection = rebuilt.model().orElseThrow().structure().children().getFirst();
        assertEquals("Projection", projection.layer().kind());
        assertEquals(scoped ? "use" : "loop", projection.layer().name());
        assertEquals("1", projection.attributes().get("outputIndex"));
        var declaration = projection.children().getFirst();
        assertEquals("Scan", declaration.layer().kind());
        assertEquals(scoped ? "use/loop" : "loop", declaration.layer().name());
        assertEquals("side", declaration.attributes().get("input/1"));
        assertEquals(List.of(emission), projection.layer().outputs());

        var reread = roundTripRebuilt(path, rebuilt.artifact());
        assertEquals("", ModelRevision.open(reread).importDiagnostic());
        var replay = reread.program().inference().graph().graph();
        var replayedScan = replay.nodes().stream().filter(node -> node.operation() instanceof GraphOperation.Scan)
                .findFirst().orElseThrow();
        var replayedSequence = replayedScan.inputs().get(1);
        var replayedMove = replay.nodes().stream().filter(node -> node.outputs().contains(replayedSequence))
                .findFirst().orElseThrow();
        assertEquals(List.of(replay.inputs().get(2)), replayedMove.inputs());
        assertEquals(List.of(replayedScan.outputs().get(1)), replay.outputs());
    }

    @Test void annotatedCapturedRevisionCanConnectTwoPortsToOneResult() throws IOException {
        var x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var a = x.neg();
        var b = x.exp();
        var schema = new StateSchema(List.of());
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(a, b)).withInputs(List.of(x)),
                schema, Map.of(), Map.of());
        var expanded = GraphCapture.capture(CaptureRequest.forward(List.of(a, b, b.neg())).withInputs(List.of(x))).graph();
        var retained = new Graph(expanded.values(), expanded.nodes(), expanded.inputs(), inference.graph().graph().outputs());
        var descriptions = Map.of(expanded.nodes().getLast().id().value(),
                new GraphAnnotations.Node("retained", "Annotation-only expression", Map.of(), List.of()));
        var program = new ModelProgram(inference, Optional.empty(), Map.of()).withPortNames(List.of("x"), List.of("a", "b"))
                .withAnnotations(new GraphAnnotations(descriptions, List.of(), Optional.of(retained)));
        var original = directory.resolve("annotated.synmodel");
        Artifacts.save(original, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var revision = ModelRevision.open(Artifacts.load(original));
        var root = revision.definition();
        var attributes = new HashMap<>(root.attributes());
        attributes.put("output/1", "captured:0");
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true).artifact();
        var destination = directory.resolve("annotated-alias.synmodel");
        Artifacts.save(destination, edited);
        var reopened = Artifacts.load(destination).program();
        assertEquals(List.of("a", "b"), reopened.outputNames());
        var physical = inference.graph().forwardOutputs().getFirst();
        assertEquals(List.of(physical, physical), reopened.inference().graph().forwardOutputs());
        var annotations = reopened.annotations().orElseThrow();
        assertEquals(descriptions, annotations.nodes());
        assertEquals(expanded.nodes(), annotations.exportGraph().orElseThrow().nodes());
        assertEquals(List.of(physical), annotations.exportGraph().orElseThrow().outputs());
    }

    @Test void legacyTopKValuesAndIndicesReopenAndRebuildWithTheSameGraph() throws IOException {
        var saved = legacyTopKArtifact();
        var stored = saved.program().structure().orElseThrow().children();
        assertEquals(List.of("cast", "Projection", "Projection"), stored.stream().map(s -> s.layer().kind()).toList());
        assertEquals("0", stored.get(1).attributes().get("outputIndex"));
        assertEquals("1", stored.get(2).attributes().get("outputIndex"));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var rebuilt = revision.build(true);
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(1, 2)), rebuilt.model().orElseThrow().outputDescriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
        var current = directory.resolve("topk.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(current, rebuilt.artifact()));
        assertEquals("", reopened.importDiagnostic());
        var steps = reopened.definition().children();
        assertEquals(List.of("narrow", "scores", "rows"), steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("cast", "topKValues", "topKIndices"), steps.stream().map(s -> s.layer().kind()).toList());
        assertEquals(Map.of("k", "2", "axis", "-1", "input/0", "previous"), steps.get(1).attributes());
        assertEquals(Map.of("k", "1", "axis", "-2", "input/0", "previous"), steps.get(2).attributes());
        assertTrue(steps.stream().allMatch(s -> s.children().isEmpty()));
        assertEquals(saved.program().inference(), reopened.build(true).artifact().program().inference());
    }

    @Test void legacyTopKProjectionsCanBeConnectedToAnExplicitlyCastInput() throws IOException {
        var saved = legacyTopKArtifact();
        var sequence = saved.program().structure().orElseThrow();
        var draft = ModelRevision.create(sequence.layer().inputs(), PrecisionPolicy.FLOAT64);
        var nodes = new ArrayList<ModelStructure>();
        String source = "in:0";
        for (var step : sequence.children()) {
            var options = new HashMap<>(step.attributes());
            options.put("input/0", source);
            nodes.add(new ModelStructure(step.layer(), step.children(), options));
            source = "out:0:" + step.layer().name();
        }
        var wired = new ModelStructure(draft.definition().layer(), nodes, Map.of("precision", "FLOAT64", "output/0", source));
        var rebuilt = draft.withDefinition(wired).build(false).artifact();
        assertEquals(saved.program().inference(), rebuilt.program().inference());
        assertEquals("", ModelRevision.open(rebuilt).importDiagnostic());
    }

    private ModelArtifact legacyTopKArtifact() throws IOException {
        var path = directory.resolve("old-topk.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/nn-topk-projections.synmodel")) {
            Files.copy(fixture, path);
        }
        return ArtifactMigration.load(path);
    }

    @ParameterizedTest
    @CsvSource({"relu, ReLU", "tanh, Tanh", "sigmoid, Sigmoid", "gelu, gelu",
            "gelu-tanh, geluTanhApproximation", "silu, silu", "identity, identity", "standalone-softplus, softplus",
            "zeros-like, zerosLike", "ones-like, onesLike"})
    void legacyStandaloneLayersReopenWithEditableNames(String fixtureName, String kind) throws IOException {
        var saved = legacyLayerArtifact(fixtureName);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var gate = revision.definition().layer();
        assertEquals(kind, gate.kind());
        assertEquals("gate", gate.name());
        assertEquals(DataType.BFLOAT16, gate.outputs().getFirst().dataType());
        var renamed = new LayerInfo("renamed", kind, gate.inputs(), gate.outputs(), gate.stateNames());
        var edited = revision.withDefinition(new ModelStructure(renamed, List.of(), revision.definition().attributes()));
        var rebuilt = edited.build(true).artifact();
        assertEquals(saved.program().inference(), rebuilt.program().inference());
        var path = directory.resolve("renamed.synmodel");
        assertEquals(renamed, ModelRevision.open(roundTripRebuilt(path, rebuilt)).definition().layer());
    }

    @ParameterizedTest
    @CsvSource({"leaky-relu, leakyRelu, negativeSlope, -0.123456789012345", "elu, elu, alpha, 1.23456789012345"})
    void legacyActivationCoefficientsCanBeEdited(String fixtureName, String kind, String attribute,
                                                  String originalValue) throws IOException {
        var saved = legacyLayerArtifact(fixtureName);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals("gate", root.layer().name());
        assertEquals(kind, root.layer().kind());
        assertEquals(originalValue, root.attributes().get(attribute));
        assertEquals(DataType.BFLOAT16, root.layer().outputs().getFirst().dataType());
        var current = Model.builder().inputExact(root.layer().inputs().getFirst());
        double coefficient = Double.parseDouble(originalValue);
        var expected = (kind.equals("elu") ? current.elu(coefficient) : current.leakyRelu(coefficient)).build();
        var rebuilt = revision.build(true).artifact();
        assertEquals(artifact(expected).program().inference(), rebuilt.program().inference());
        assertNotEquals(saved.program().inference(), rebuilt.program().inference());

        var attributes = new HashMap<>(root.attributes());
        attributes.put(attribute, "0.5");
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true).artifact();
        assertNotEquals(rebuilt.program().inference(), edited.program().inference());
        var reopened = ModelRevision.open(edited);
        assertEquals("", reopened.importDiagnostic());
        assertEquals(root.layer(), reopened.definition().layer());
        assertEquals("0.5", reopened.definition().attributes().get(attribute));
    }

    @Test void narrowEluWithStrictNegativeBranchReopensAndRebuildsWithFloat32Work() throws IOException {
        var saved = legacyLayerArtifact("narrow-elu");
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var layers = revision.definition().children();
        assertEquals(List.of("gate", "tail"), layers.stream().map(node -> node.layer().name()).toList());
        assertEquals("1.5", layers.getFirst().attributes().get("alpha"));
        var current = Model.builder().inputExact(layers.getFirst().layer().inputs().getFirst())
                .named("gate").elu(1.5).named("tail").leakyRelu(.25).build();
        var rebuilt = revision.build(true).artifact();
        assertNotEquals(saved.program().inference(), rebuilt.program().inference());
        assertEquals(artifact(current).program().inference(), rebuilt.program().inference());
        assertEquals("", ModelRevision.open(rebuilt).importDiagnostic());
    }

    @ParameterizedTest
    @CsvSource({"softmax-bf16, softmax, BFLOAT16, BFLOAT16", "softmax-mixed-bf16, softmax, MIXED_BFLOAT16, FLOAT32",
            "log-softmax-bf16, logSoftmax, BFLOAT16, BFLOAT16", "log-softmax-mixed-bf16, logSoftmax, MIXED_BFLOAT16, FLOAT32"})
    void legacySoftmaxesReopenWithEditableAxisAndOriginalDtype(String fixtureName, String kind, PrecisionPolicy policy,
                                                               DataType outputType) throws IOException {
        var saved = legacyLayerArtifact(fixtureName);
        assertFalse(saved.program().structure().orElseThrow().attributes().containsKey("precision"));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals("gate", root.layer().name());
        assertEquals(kind, root.layer().kind());
        assertEquals("-2", root.attributes().get("axis"));
        assertEquals(DataType.BFLOAT16, root.layer().inputs().getFirst().dataType());
        assertEquals(outputType, root.layer().outputs().getFirst().dataType());
        var rebuilt = revision.build(true);
        assertEquals(policy, rebuilt.model().orElseThrow().precision());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());

        var attributes = new HashMap<>(root.attributes());
        attributes.put("axis", "-1");
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true).artifact();
        assertNotEquals(saved.program().inference(), edited.program().inference());
        var reopened = ModelRevision.open(edited);
        assertEquals("", reopened.importDiagnostic());
        assertEquals(root.layer(), reopened.definition().layer());
        assertEquals("-1", reopened.definition().attributes().get("axis"));
        assertEquals(edited.program().inference(), reopened.build(true).artifact().program().inference());
    }

    @ParameterizedTest
    @CsvSource({"min, min, MIXED_BFLOAT16, BFLOAT16", "max, max, MIXED_BFLOAT16, BFLOAT16",
            "prod, prod, MIXED_BFLOAT16, BFLOAT16",
            "sum-bf16, sum, BFLOAT16, BFLOAT16", "sum-mixed-bf16, sum, MIXED_BFLOAT16, FLOAT32",
            "mean-bf16, mean, BFLOAT16, BFLOAT16", "mean-mixed-bf16, mean, MIXED_BFLOAT16, FLOAT32",
            "log-sum-exp-bf16, logSumExp, BFLOAT16, BFLOAT16", "log-sum-exp-mixed-bf16, logSumExp, MIXED_BFLOAT16, FLOAT32",
            "variance-bf16, variance, BFLOAT16, BFLOAT16", "variance-mixed-bf16, variance, MIXED_BFLOAT16, FLOAT32",
            "standard-deviation-bf16, standardDeviation, BFLOAT16, BFLOAT16",
            "standard-deviation-mixed-bf16, standardDeviation, MIXED_BFLOAT16, FLOAT32",
            "l1-norm-bf16, l1Norm, BFLOAT16, BFLOAT16", "l1-norm-mixed-bf16, l1Norm, MIXED_BFLOAT16, FLOAT32",
            "l2-norm-bf16, l2Norm, BFLOAT16, BFLOAT16", "l2-norm-mixed-bf16, l2Norm, MIXED_BFLOAT16, FLOAT32"})
    void legacyReductionReopensWithEditableAxes(String fixture, String kind, PrecisionPolicy policy, DataType outputType)
            throws IOException {
        var saved = legacyLayerArtifact(fixture);
        assertFalse(saved.program().structure().orElseThrow().attributes().containsKey("precision"));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals(kind, root.layer().kind());
        assertEquals("summary", root.layer().name());
        assertEquals("[-1, 0]", root.attributes().get("axes"));
        assertEquals("true", root.attributes().get("keepDimensions"));
        var input = new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 3, 4));
        assertEquals(List.of(input), root.layer().inputs());
        assertEquals(List.of(new TensorDescriptor(outputType, Shape.of(1, 3, 1))), root.layer().outputs());
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var attributes = new HashMap<>(root.attributes());
        attributes.put("axes", "[-2]");
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true).artifact();
        var builder = Model.builder().inputExact(input).precision(policy).named("summary");
        var expected = switch (kind) {
            case "sum" -> builder.sum(-2, true);
            case "mean" -> builder.mean(-2, true);
            case "min" -> builder.min(-2, true);
            case "max" -> builder.max(-2, true);
            case "prod" -> builder.prod(-2, true);
            case "logSumExp" -> builder.logSumExp(-2, true);
            case "variance" -> builder.variance(-2, true);
            case "standardDeviation" -> builder.standardDeviation(-2, true);
            case "l1Norm" -> builder.l1Norm(-2, true);
            case "l2Norm" -> builder.l2Norm(-2, true);
            default -> throw new AssertionError(kind);
        };
        assertEquals(artifact(expected.build()).program().inference(), edited.program().inference());
        var reopened = ModelRevision.open(edited);
        assertEquals("", reopened.importDiagnostic());
        assertEquals("[-2]", reopened.definition().attributes().get("axes"));
        assertEquals(kind, reopened.definition().layer().kind());
        assertEquals("summary", reopened.definition().layer().name());
        assertEquals("true", reopened.definition().attributes().get("keepDimensions"));
        assertEquals(List.of(new TensorDescriptor(outputType, Shape.of(2, 1, 4))), reopened.definition().layer().outputs());
    }

    @ParameterizedTest
    @CsvSource(delimiter = '|', value = {
            "squeeze     | squeeze    | axis | -2            | -4",
            "expand-dims | expandDims | axis | -1            | -5",
            "permute     | permute    | axes | [-1, 0, 1, 2] | [1, -1, 2, 0]",
            "tile        | tile       | repeats | [2, 1, 3, 2] | [1, 3, 0, 1]",
            "cast        | cast       | targetType | FLOAT64 | INT32",
            "select      | select     | index | -1 | 0",
            "select      | select     | axis  | -1 | -2",
            "one-hot     | oneHot     | depth | 3  | 5",
            "arg-max     | argMax     | axis  | -1 | -2",
            "arg-max     | argMax     | keepDimensions | false | true",
            "arg-min     | argMin     | axis  | -1 | -2",
            "arg-min     | argMin     | keepDimensions | true | false",
            "max-pool-1d-record | MaxPool1d | strideWidth | 3 | 2",
            "average-pool-2d | AveragePool2d | strideWidth | 3 | 2",
            "max-pool-3d | MaxPool3d | strideDepth | 1 | 2"})
    void legacyUnaryLayerReopensAndAppliesEditedAttribute(String fixture, String kind, String attribute,
                                                          String originalValue, String editedValue) throws IOException {
        var saved = legacyLayerArtifact(fixture);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals(kind, root.layer().kind());
        assertEquals("bridge", root.layer().name());
        assertEquals(originalValue, root.attributes().get(attribute));
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var attributes = new HashMap<>(root.attributes());
        attributes.put(attribute, editedValue);
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true);
        var input = root.layer().inputs().getFirst();
        var builder = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64).named("bridge");
        var expected = switch (kind) {
            case "squeeze" -> builder.squeeze(-4).build();
            case "expandDims" -> builder.expandDims(-5).build();
            case "permute" -> builder.permute(1, -1, 2, 0).build();
            case "tile" -> builder.tile(1, 3, 0, 1).build();
            case "cast" -> builder.cast(DataType.INT32).build();
            case "select" -> builder.select(Integer.parseInt(attributes.get("axis")),
                    Long.parseLong(attributes.get("index"))).build();
            case "oneHot" -> builder.oneHot(5).build();
            case "argMax" -> builder.argMax(Integer.parseInt(attributes.get("axis")),
                    Boolean.parseBoolean(attributes.get("keepDimensions"))).build();
            case "argMin" -> builder.argMin(Integer.parseInt(attributes.get("axis")),
                    Boolean.parseBoolean(attributes.get("keepDimensions"))).build();
            case "MaxPool1d" -> builder.maxPool1d(new MaxPool1dAttrs(2, 2, 1, 2, true)).build();
            case "AveragePool2d" -> builder.averagePool2d(new AveragePool2dAttrs(2, 2, 1, 2, 0, 1, 1, 2, true)).build();
            case "MaxPool3d" -> builder.maxPool3d(new MaxPool3dAttrs(2, 3, 2, 2, 2, 3, 1, 0, 1, 3, 1, 2, true)).build();
            default -> throw new AssertionError(kind);
        };
        assertNotEquals(saved.program().inference(), edited.artifact().program().inference());
        assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());
        var path = directory.resolve("edited.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        assertEquals(expected.structure().children().getFirst().layer(), reopened.definition().layer());
        assertEquals(editedValue, reopened.definition().attributes().get(attribute));
    }

    @Test void legacyFlattenReopensAndAppliesEditedAxisRange() throws IOException {
        var saved = legacyLayerArtifact("flatten");
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals("features", root.layer().name());
        assertEquals("Flatten", root.layer().kind());
        assertEquals(DataType.BFLOAT16, root.layer().outputs().getFirst().dataType());
        assertEquals("-3", root.attributes().get("startAxis"));
        assertEquals("-2", root.attributes().get("endAxis"));
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var attributes = new HashMap<>(root.attributes());
        attributes.put("startAxis", "-2");
        attributes.put("endAxis", "-1");
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true);
        var input = root.layer().inputs().getFirst();
        var expected = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64)
                .named("features").flatten(-2, -1).build();
        assertNotEquals(saved.program().inference(), edited.artifact().program().inference());
        assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());

        var path = directory.resolve("edited.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        assertEquals(expected.layers().getFirst(), reopened.definition().layer());
        assertEquals("-2", reopened.definition().attributes().get("startAxis"));
        assertEquals("-1", reopened.definition().attributes().get("endAxis"));
    }

    @Test void legacySliceAxisReopensAndAppliesEditedBoundsAxisAndStride() throws IOException {
        var saved = legacyLayerArtifact("slice-axis");
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals("crop", root.layer().name());
        assertEquals("sliceAxis", root.layer().kind());
        assertEquals(List.of(new TensorDescriptor(DataType.BFLOAT16, Shape.of(4, 3))), root.layer().outputs());
        Map.of("axis", "-1", "start", "5", "end", "0", "step", "-2")
                .forEach((key, value) -> assertEquals(value, root.attributes().get(key), key));
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var changes = Map.of("axis", "-2", "start", "0", "end", "4", "step", "3");
        var attributes = new HashMap<>(root.attributes());
        attributes.putAll(changes);
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true);
        var expected = Model.builder().inputExact(root.layer().inputs().getFirst()).precision(PrecisionPolicy.FLOAT64)
                .named("crop").sliceAxis(-2, 0, 4, 3).build();
        assertNotEquals(saved.program().inference(), edited.artifact().program().inference());
        assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());

        var path = directory.resolve("edited.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        assertEquals(expected.layers().getFirst(), reopened.definition().layer());
        assertEquals(List.of(new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 6))), reopened.definition().layer().outputs());
        changes.forEach((key, value) -> assertEquals(value, reopened.definition().attributes().get(key), key));
    }

    @Test void legacyPadReopensAndAppliesEditedWidthsAndFill() throws IOException {
        var saved = legacyLayerArtifact("pad");
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals("border", root.layer().name());
        assertEquals("pad", root.layer().kind());
        assertEquals(List.of(new TensorDescriptor(DataType.BFLOAT16, Shape.of(3, 5))), root.layer().outputs());
        assertEquals("[1, 0]", root.attributes().get("before"));
        assertEquals("[0, 2]", root.attributes().get("after"));
        assertEquals(ScalarValue.bfloat16(-.75f).toString(), root.attributes().get("value"));
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var attributes = new HashMap<>(root.attributes());
        attributes.putAll(Map.of("before", "[0, 2]", "after", "[2, 1]", "value", "1.5"));
        var edited = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attributes)).build(true);
        var fill = ScalarValue.bfloat16(1.5f);
        var expected = Model.builder().inputExact(root.layer().inputs().getFirst()).precision(PrecisionPolicy.FLOAT64)
                .named("border").pad(new long[]{0, 2}, new long[]{2, 1}, fill).build();
        assertNotEquals(saved.program().inference(), edited.artifact().program().inference());
        assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());

        var path = directory.resolve("edited.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        var restored = reopened.definition();
        assertEquals(expected.layers().getFirst(), restored.layer());
        assertEquals(List.of(new TensorDescriptor(DataType.BFLOAT16, Shape.of(4, 6))), restored.layer().outputs());
        assertEquals("[0, 2]", restored.attributes().get("before"));
        assertEquals("[2, 1]", restored.attributes().get("after"));
        assertEquals(fill.toString(), restored.attributes().get("value"));
    }

    private ModelArtifact legacyLayerArtifact(String fixtureName) throws IOException {
        var path = directory.resolve("old.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/nn-" + fixtureName + ".synmodel")) {
            Files.copy(fixture, path);
        }
        return ArtifactMigration.load(path);
    }

    @Test void exactInputReluReopensWithItsPrecisionAndEditableName() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var policy = PrecisionPolicy.FLOAT16;
        var model = Model.builder().inputExact(input).precision(policy).named("gate").relu().build();
        var path = directory.resolve("exact-relu.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var gate = root.children().getFirst();
        assertEquals("gate", gate.layer().name());
        assertEquals("ReLU", gate.layer().kind());
        assertEquals(List.of(input), gate.layer().inputs());
        assertEquals(List.of(input), gate.layer().outputs());
        var renamed = new LayerInfo("threshold", "ReLU", List.of(input), List.of(input), List.of());
        var edit = revision.withDefinition(new ModelStructure(root.layer(),
                List.of(new ModelStructure(renamed, gate.children(), gate.attributes())), root.attributes())).build(true);
        assertEquals(policy, edit.model().orElseThrow().precision());
        assertEquals(saved.program().inference(), edit.artifact().program().inference());
        var reopened = ModelRevision.open(edit.artifact());
        assertEquals("", reopened.importDiagnostic());
        assertEquals(renamed, reopened.definition().children().getFirst().layer());
    }

    @Test void sequenceWithoutAnExactInputFlagStillPreparesItsReluInput() {
        var saved = artifact(Model.builder().input(INPUT).precision(PrecisionPolicy.FLOAT16).named("gate").relu().build());
        assertFalse(saved.program().structure().orElseThrow().attributes().containsKey("exactInput"));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var rebuilt = revision.build(true);
        assertEquals(DataType.FLOAT16, rebuilt.model().orElseThrow().outputDescriptor().dataType());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void namedReluPreservesExplicitCastAndRemainsEditableAfterReopening() throws IOException {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(2, 4));
        var model = Model.builder().input(input.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("narrow").cast(DataType.FLOAT32).named("act").relu().build();
        assertEquals(DataType.FLOAT32, model.forward(input).descriptor().dataType());

        var path = directory.resolve("relu.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var children = root.children();
        assertEquals(List.of("narrow", "act"), children.stream().map(node -> node.layer().name()).toList());
        var relu = children.getLast();
        assertEquals("ReLU", relu.layer().kind());
        assertEquals("previous", relu.attributes().get("input/0"));

        var renamed = new LayerInfo("renamed", "ReLU", relu.layer().inputs(), relu.layer().outputs(), relu.layer().stateNames());
        var edited = new ModelStructure(root.layer(), List.of(children.getFirst(),
                new ModelStructure(renamed, relu.children(), relu.attributes())), root.attributes());
        var rebuilt = revision.withDefinition(edited).build(true);
        assertEquals(renamed, rebuilt.model().orElseThrow().layers().getLast());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void namedActivationsReopenWithTheirKindsAndWiring(boolean legacy) throws IOException {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(2, 4));
        var model = Model.builder().input(input.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("narrow").cast(DataType.FLOAT32).named("pass").identity()
                .named("squash").tanh().named("gate").sigmoid()
                .named("exact").gelu().named("approx").geluTanhApproximation().named("swish").silu()
                .named("smooth").softplus().named("probabilities").softmax(-2).named("logs").logSoftmax(-2).build();
        var path = directory.resolve("activations.synmodel");
        ModelArtifact saved;
        if (legacy) saved = roundTripLegacy(path, artifact(model));
        else {
            Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
            saved = Artifacts.load(path);
        }
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());

        var steps = revision.definition().children();
        assertEquals(List.of("narrow", "pass", "squash", "gate", "exact", "approx", "swish", "smooth", "probabilities", "logs"),
                steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("cast", "identity", "Tanh", "Sigmoid", "gelu", "geluTanhApproximation", "silu",
                        "softplus", "softmax", "logSoftmax"),
                steps.stream().map(s -> s.layer().kind()).toList());
        for (var activation : steps.subList(1, steps.size()))
            assertEquals("previous", activation.attributes().get("input/0"), activation.layer().name());
        if (!legacy) {
            var ports = new AuthoredPorts(revision.authoredSource().orElseThrow().graph());
            for (int i = 2; i < steps.size(); i++)
                assertEquals(List.of(steps.get(i - 1).anchor().orElseThrow().result()), ports.inputs(steps.get(i)));
        }
        assertEquals("-2", steps.get(8).attributes().get("axis"));
        assertEquals("-2", steps.get(9).attributes().get("axis"));
        var rebuilt = revision.build(true);
        assertEquals(new TensorDescriptor(DataType.FLOAT32, input.descriptor().shape()),
                rebuilt.model().orElseThrow().forward(input).descriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void namedLeakyReluAndEluReopenWithTheirFullPrecisionCoefficients() throws IOException {
        double slope = -0.123456789012345;
        double alpha = 1.23456789012345;
        var model = Model.builder().input(DataType.FLOAT64, 2, 4)
                .named("leaky").leakyRelu(slope).named("exponential").elu(alpha).build();
        var path = directory.resolve("coefficients.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());

        var steps = revision.definition().children();
        assertEquals(List.of("leaky", "exponential"), steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("leakyRelu", "elu"), steps.stream().map(s -> s.layer().kind()).toList());
        assertEquals(Double.toString(slope), steps.getFirst().attributes().get("negativeSlope"));
        assertEquals(Double.toString(alpha), steps.getLast().attributes().get("alpha"));
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());
    }

    @Test void rejectsInvalidActivationValuesAndEditsMixedBfloat16WithoutRetypingPorts() throws IOException {
        var input = new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 4));
        var model = Model.builder().inputExact(input).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("alpha").elu(0.75).named("axis").softmax(-1).build();
        var path = directory.resolve("mixed-activation.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(path));
        var layers = revision.definition().children();
        var alpha = layers.getFirst().useId().orElseThrow();
        var axis = layers.getLast().useId().orElseThrow();
        assertSame(revision, revision.withActivationParameter(alpha, 0.75));
        assertThrows(IllegalArgumentException.class, () -> revision.withActivationParameter(alpha, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> revision.withActivationAxis(axis, -3));
        var edited = revision.withActivationParameter(alpha, 0.5).withActivationAxis(axis, -2).build(true);
        var expected = Model.builder().inputExact(input).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("alpha").elu(0.5).named("axis").softmax(-2).build();
        assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void unrankedActivationAxisEditsReplaceTheNativeRecipe(boolean logarithm) throws IOException {
        var original = unrankedActivation(logarithm, -1);
        var path = directory.resolve("unranked-activation.synmodel");
        Artifacts.save(path, ModelPreparation.inference(original, original.initialState()));
        var revision = ModelRevision.open(Artifacts.load(path));
        assertEquals("", revision.importDiagnostic());
        var originalUses = revision.definition().children();
        var activationId = originalUses.get(1).useId().orElseThrow();

        var edited = revision.withActivationAxis(activationId, 0).build(true).artifact();
        var editedPath = directory.resolve("edited-unranked-activation.synmodel");
        Artifacts.save(editedPath, edited);
        var reopened = ModelRevision.open(Artifacts.load(editedPath));
        assertEquals("", reopened.importDiagnostic());
        var uses = reopened.definition().children();
        assertEquals(originalUses.stream().map(ModelStructure::useId).toList(),
                uses.stream().map(ModelStructure::useId).toList());
        assertEquals("0", uses.get(1).attributes().get("axis"));
        var ports = new AuthoredPorts(reopened.authoredSource().orElseThrow().graph());
        assertEquals(List.of(uses.getFirst().anchor().orElseThrow().result()), ports.inputs(uses.get(1)));
        assertEquals(List.of(uses.get(1).anchor().orElseThrow().result()), ports.inputs(uses.getLast()));
    }

    private static Model unrankedActivation(boolean logarithm, int axis) {
        var builder = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()))
                .named("before").identity().named("normalize");
        var normalized = logarithm ? builder.logSoftmax(axis) : builder.softmax(axis);
        return normalized.named("after").identity().build();
    }

    @Test void namedReductionAfterCastReopensWithItsAxesAndPrecision() throws IOException {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(2, 3, 4));
        var model = Model.builder().input(input.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("narrow").cast(DataType.FLOAT32).named("total").sum(new int[]{0, -1}, true).build();
        var expected = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 1));
        assertEquals(expected, model.forward(input).descriptor());

        var path = directory.resolve("sum.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var total = revision.definition().children().getLast();
        assertEquals("total", total.layer().name());
        assertEquals("sum", total.layer().kind());
        assertEquals(Map.of("axes", "[0, -1]", "keepDimensions", "true", "input/0", "previous"), total.attributes());
        var rebuilt = revision.build(true);
        assertEquals(expected, rebuilt.model().orElseThrow().forward(input).descriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void namedShapeTransformsReopenWithTheirNegativeAxesAndWiring() throws IOException {
        var input = Tensor.input(DataType.INT32, Shape.of(2, 1, 3));
        var model = Model.builder().input(input.descriptor())
                .named("remove").squeeze(-2).named("insert").expandDims(-3)
                .named("reorder").permute(-1, 0, 1).build();
        var path = directory.resolve("shape-transforms.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());

        var steps = revision.definition().children();
        assertEquals(List.of("remove", "insert", "reorder"), steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("squeeze", "expandDims", "permute"), steps.stream().map(s -> s.layer().kind()).toList());
        assertEquals(List.of(Map.of("axis", "-2", "input/0", "previous"),
                Map.of("axis", "-3", "input/0", "previous"), Map.of("axes", "[-1, 0, 1]", "input/0", "previous")),
                steps.stream().map(ModelStructure::attributes).toList());
        assertEquals(List.of(Shape.of(2, 3), Shape.of(1, 2, 3), Shape.of(3, 1, 2)),
                steps.stream().map(s -> s.layer().outputs().getFirst().shape()).toList());
        var rebuilt = revision.build(true);
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(3, 1, 2)),
                rebuilt.model().orElseThrow().forward(input).descriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @ParameterizedTest
    @CsvSource({"reshape, true", "reshape, false", "expand, true", "expand, false",
            "full, true", "full, false", "iota, true", "iota, false"})
    void symbolicLayerTargetReopensAndCanBeEdited(String kind, boolean factory) throws IOException {
        var batch = new DynamicDimension("B");
        var one = new StaticDimension(1);
        var three = new StaticDimension(3);
        var input = new TensorDescriptor(DataType.BFLOAT16, Shape.ofDimensions(batch, one, three));
        boolean expand = kind.equals("expand");
        var target = expand ? Shape.ofDimensions(batch, new StaticDimension(2), three) : Shape.ofDimensions(batch, three);
        var original = symbolicTargetModel(kind, input, target);
        ModelArtifact saved;
        if (factory) {
            saved = legacyLayerArtifact("symbolic-" + kind);
        } else {
            var path = directory.resolve("builder.synmodel");
            saved = roundTripLegacy(path, artifact(original));
        }
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var step = factory ? root : root.children().getFirst();
        assertEquals(original.layers().getFirst(), step.layer());
        assertEquals(target, step.layer().outputs().getFirst().shape());
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var changed = expand ? Shape.ofDimensions(batch, new DynamicDimension("copies"), three)
                : Shape.ofDimensions(one, three, batch);
        var attributes = new HashMap<>(step.attributes());
        attributes.put("shape", changed.toString());
        var edited = new ModelStructure(step.layer(), step.children(), attributes);
        var definition = factory ? edited : new ModelStructure(root.layer(), List.of(edited), root.attributes());
        var result = revision.withDefinition(definition).build(true);
        var model = symbolicTargetModel(kind, input, changed);
        assertNotEquals(saved.program().inference(), result.artifact().program().inference());
        assertEquals(artifact(model).program().inference(), result.artifact().program().inference());

        var path = directory.resolve("edited.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(path, result.artifact()));
        assertEquals("", reopened.importDiagnostic());
        var restored = factory ? reopened.definition() : reopened.definition().children().getFirst();
        assertEquals(model.layers().getFirst(), restored.layer());
        assertEquals(changed, restored.layer().outputs().getFirst().shape());
    }

    private static Model symbolicTargetModel(String kind, TensorDescriptor input, Shape target) {
        var builder = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64).named("bridge");
        return switch (kind) {
            case "reshape" -> builder.reshape(target).build();
            case "expand" -> builder.expand(target).build();
            case "full" -> builder.full(target, ScalarValue.int64(9_007_199_254_740_993L)).build();
            case "iota" -> builder.iota(target, -2, DataType.INT32).build();
            default -> throw new AssertionError(kind);
        };
    }

    @Test void editingTargetRetainsTypedDimensionsWhenInsertingAnAxis() throws IOException {
        var first = DimensionExpressions.unknown(1, Optional.empty());
        var second = DimensionExpressions.unknown(1, Optional.empty());
        var batch = new DynamicDimension("batch,group");
        var width = DimensionExpressions.ceilingDivide(new DynamicDimension("width"), 2);
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(first, second, batch, width, new StaticDimension(1)));
        var target = Shape.ofDimensions(first, second, batch, width, new StaticDimension(2));
        var model = Model.builder().inputExact(input).named("grow").expand(target).build();
        var path = directory.resolve("derived.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(path, artifact(model)));
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var step = root.children().getFirst();
        var saved = step.layer().outputs().getFirst().shape();
        assertNotEquals(saved.dimension(0), saved.dimension(1));
        var changed = Shape.ofDimensions(new StaticDimension(1), saved.dimension(0), saved.dimension(1), batch, width,
                new StaticDimension(5));
        var attributes = new HashMap<>(step.attributes());
        attributes.put("shape", changed.toString());
        var updated = new ModelStructure(step.layer(), step.children(), attributes);
        var result = revision.withDefinition(new ModelStructure(root.layer(), List.of(updated), root.attributes())).build(true);
        assertEquals(changed, result.model().orElseThrow().outputDescriptors().getFirst().shape());
    }

    @Test void reshapeExpandTileAndSliceReopenWithTheirGeometry() throws IOException {
        var input = Tensor.input(DataType.INT32, Shape.of(2, 3));
        var model = Model.builder().input(input.descriptor())
                .named("group").reshape(Shape.of(3, 1, 2)).named("broadcast").expand(Shape.of(3, 4, 2))
                .named("repeat").tile(2, 1, 3).named("crop").sliceAxis(-1, 5, 1, -2).build();
        var path = directory.resolve("shape-geometry.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());

        var steps = revision.definition().children();
        assertEquals(List.of("group", "broadcast", "repeat", "crop"), steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("reshape", "expand", "tile", "sliceAxis"), steps.stream().map(s -> s.layer().kind()).toList());
        assertEquals(List.of(Map.of("input/0", "previous"),
                Map.of("input/0", "previous"),
                Map.of("repeats", "[2, 1, 3]", "input/0", "previous"),
                Map.of("axis", "-1", "start", "5", "end", "1", "step", "-2", "input/0", "previous")),
                steps.stream().map(ModelStructure::attributes).toList());
        var rebuilt = revision.build(true);
        var restored = rebuilt.model().orElseThrow();
        assertEquals(List.of(Shape.of(3, 1, 2), Shape.of(3, 4, 2), Shape.of(6, 4, 6), Shape.of(6, 4, 2)),
                restored.layers().stream().map(layer -> layer.outputs().getFirst().shape()).toList());
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(6, 4, 2)), restored.forward(input).descriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void flattenPadAndCastReopenWithTheirParameters() throws IOException {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(2, 3, 4, 5));
        var model = Model.builder().input(input.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("group").flatten(-3, -2)
                .named("border").pad(new long[]{1, 0, 2}, new long[]{0, 3, 0}, ScalarValue.float64(-0.0))
                .named("convert").cast(DataType.INT32).build();
        var expected = new TensorDescriptor(DataType.INT32, Shape.of(3, 15, 7));
        assertEquals(expected, model.forward(input).descriptor());

        var path = directory.resolve("flatten-pad-cast.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var steps = revision.definition().children();
        assertEquals(List.of("group", "border", "convert"), steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("Flatten", "pad", "cast"), steps.stream().map(s -> s.layer().kind()).toList());
        assertEquals(List.of(Map.of("startAxis", "-3", "endAxis", "-2", "input/0", "previous"),
                Map.of("before", "[1, 0, 2]", "after", "[0, 3, 0]",
                        "value", "ScalarValue[dataType=FLOAT64, bits=0x8000000000000000]", "input/0", "previous"),
                Map.of("targetType", "INT32", "input/0", "previous")),
                steps.stream().map(ModelStructure::attributes).toList());
        var rebuilt = revision.build(true);
        assertEquals(expected, rebuilt.model().orElseThrow().forward(input).descriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void selectionLayersReopenWithTheirCoordinatesFlagsAndDepth() throws IOException {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 4));
        var model = Model.builder().input(input.descriptor())
                .named("row").select(-2, -1).named("peak").argMax(-2, false)
                .named("trough").argMin(-1, true).named("classes").oneHot(5).build();
        var path = directory.resolve("selection.synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());

        var steps = revision.definition().children();
        assertEquals(List.of("row", "peak", "trough", "classes"), steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("select", "argMax", "argMin", "oneHot"), steps.stream().map(s -> s.layer().kind()).toList());
        assertEquals(List.of(Map.of("axis", "-2", "index", "-1", "input/0", "previous"),
                Map.of("axis", "-2", "keepDimensions", "false", "input/0", "previous"),
                Map.of("axis", "-1", "keepDimensions", "true", "input/0", "previous"),
                Map.of("depth", "5", "input/0", "previous")), steps.stream().map(ModelStructure::attributes).toList());

        var rebuilt = revision.build(true);
        var restored = rebuilt.model().orElseThrow();
        assertEquals(List.of(Shape.of(2, 4), Shape.of(4), Shape.of(1), Shape.of(1, 5)),
                restored.layers().stream().map(layer -> layer.outputs().getFirst().shape()).toList());
        assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(1, 5)), restored.forward(input).descriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void constantSourcesReopenWithTheirShapesTypedFillAndIotaAxis() throws IOException {
        var fill = Model.builder().input(INPUT).named("zeros").zerosLike()
                .named("fill").full(Shape.scalar(), ScalarValue.int64(9_007_199_254_740_993L)).build();
        assertConstantSourceReopens(fill, Map.of("valueType", "INT64",
                "value", "ScalarValue[dataType=INT64, bits=0x0020000000000001]", "input/0", "previous"));

        var grid = Model.builder().input(INPUT).named("ones").onesLike()
                .named("grid").iota(Shape.of(2, 3, 1), -2, DataType.INT32).build();
        assertConstantSourceReopens(grid, Map.of("axis", "-2", "type", "INT32", "input/0", "previous"));
    }

    private void assertConstantSourceReopens(Model model, Map<String, String> sourceAttributes) throws IOException {
        var path = directory.resolve(model.layers().getLast().name() + ".synmodel");
        var saved = roundTripLegacy(path, artifact(model));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var steps = revision.definition().children();
        assertEquals(model.layers(), steps.stream().map(ModelStructure::layer).toList());
        assertEquals(Map.of("input/0", "previous"), steps.getFirst().attributes());
        assertEquals(sourceAttributes, steps.getLast().attributes());
        var rebuilt = revision.build(true);
        assertEquals(model.outputDescriptor(), rebuilt.model().orElseThrow().outputDescriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void refusesAnAttentionRewireWhenAnotherUseConsumesUnpublishedWeights() {
        var inputs = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 2));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 2));
        var cross = Attention.cross("cross", inputs, memory, memory, Attention.Options.defaults(1, PrecisionPolicy.FLOAT32, 7));
        var model = attentionWithObserver(inputs, memory, cross);
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var uses = source.structure().children();
        var weights = source.graph().nodes().stream().filter(node -> node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof NeuralOperation.ScaledDotProductAttention)
                .findFirst().orElseThrow().outputs().get(1);
        var observed = revision.withOperand(uses.getLast().useId().orElseThrow(), 0, new ModelStructure.Anchor(List.of(), weights));
        var alternate = source.inputs().stream().filter(port -> port.name().equals("replacement")).findFirst().orElseThrow();
        var error = assertThrows(IllegalArgumentException.class, () -> observed.withOperand(uses.getFirst().useId().orElseThrow(), 0,
                new ModelStructure.Anchor(List.of(), source.graph().inputs().get(alternate.graphInputIndex()))));
        assertTrue(error.getMessage().contains("independently observed"));
    }

    @Test void anUnrelatedRetypeLeavesTheAttentionTupleAtItsOriginalPorts() {
        var inputs = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 2));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 2));
        var cross = Attention.cross("cross", inputs, memory, memory,
                Attention.Options.defaults(1, PrecisionPolicy.FLOAT32, 7).returnWeights(true));
        var model = attentionWithObserver(inputs, memory, cross);
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var before = source.structure().children().getFirst().children().getFirst();
        var observer = source.structure().children().getLast();
        var key = source.inputs().stream().filter(port -> port.name().equals("k")).findFirst().orElseThrow();
        var built = revision.withOperand(observer.useId().orElseThrow(), 0,
                new ModelStructure.Anchor(List.of(), source.graph().inputs().get(key.graphInputIndex()))).build(true);
        assertEquals(memory, built.model().orElseThrow().outputDescriptor());
        var after = ModelRevision.open(built.artifact()).definition().children().getFirst().children().getFirst();
        assertEquals(before.useId(), after.useId());
        assertEquals(cross.outputDescriptors(), after.layer().outputs());
    }

    @Test void anAttentionResultPortCannotBeRemovedEvenIfItIsNotPublished() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var attention = Attention.self("attend", input,
                Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 7).returnWeights(true));
        var model = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                .then("context", attention, 0).named("next").linear(4, false).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var uses = source.structure().children();
        var weights = uses.getFirst().children().getFirst().children().getLast();
        var alias = new AuthoredPorts(source.graph()).producer(weights.anchor().orElseThrow().result());
        var from = new ModelStructure.Anchor(List.of(), alias.inputs().getFirst());
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(weights.useId().orElseThrow(), from));
        assertTrue(error.getMessage().contains("Cannot remove a scope output boundary"));
        var resized = revision.withLinearWidth(uses.getLast().useId().orElseThrow(), 6).build(true).artifact();
        var reopened = ModelRevision.open(resized).authoredSource().orElseThrow();
        assertEquals(Shape.of(1, 2, 6), reopened.structure().layer().outputs().getFirst().shape());
    }

    @Test void resizingALinearDetachedFromAnAttentionTupleKeepsBothAttentionResults() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var attention = Attention.self("attend", input,
                Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 7).returnWeights(true));
        var model = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32).input("replacement", input)
                .named("project").linear(4, false).then("context", attention, 0).build();
        var initial = model.initialState();
        var revision = ModelRevision.open(ModelPreparation.inference(model, initial));
        var source = revision.authoredSource().orElseThrow();
        var uses = source.structure().children();
        var tuple = uses.getLast().children().getFirst();
        var from = new ModelStructure.Anchor(List.of(), source.graph().inputs().get(source.inputs().get(1).graphInputIndex()));
        var edited = revision.withOperand(tuple.useId().orElseThrow(), 0, from)
                .withLinearWidth(uses.getFirst().useId().orElseThrow(), 6).build(true).artifact();
        var after = ModelRevision.open(edited).authoredSource().orElseThrow();
        var result = after.structure().children().getLast().children().getFirst();
        assertEquals(tuple.useId(), result.useId());
        assertEquals(attention.outputDescriptors(), result.layer().outputs());
        assertEquals(input, after.structure().layer().outputs().getFirst());
        assertEquals(Shape.of(6, 4), edited.state().schema().entry("project/weight").descriptor().shape());
        for (var entry : initial.schema().entries()) if (!entry.name().equals("project/weight"))
            assertEquals(-1L, initial.data(entry.name()).mismatch(edited.state().data(entry.name())), entry.name());
    }

    private static Model attentionWithObserver(TensorDescriptor input, TensorDescriptor memory, Model cross) {
        return Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                .input("k", memory).input("v", memory).input("replacement", input)
                .then("context", cross, 0, "k", "v").named("observer").identity().build();
    }

    @Test void parameterOnlyAttentionInsideAConditionalPreservesTheLegacyInferenceGraph() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 2));
        var options = Attention.Options.defaults(1, PrecisionPolicy.FLOAT32, 7);
        var predicate = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                .sum(new int[]{0, 1, 2}, false).cast(DataType.BOOL).build();
        var authored = ControlFlow.conditional("branch", predicate, Attention.self("left", input, options),
                Attention.self("right", input, options));
        var legacy = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.BLOCKS, () ->
                ControlFlow.conditional("branch", predicate, Attention.self("left", input, options),
                        Attention.self("right", input, options)));
        var expected = ModelPreparation.inference(legacy, legacy.initialState()).program().inference();
        var observed = ModelPreparation.inference(authored, authored.initialState()).program().inference();
        assertEquals(expected, observed);
    }

    @Test void noOpAttentionReconnectCannotReadAnAliasFromASiblingRegion() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 2));
        var options = Attention.Options.defaults(1, PrecisionPolicy.FLOAT32, 7);
        var predicate = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                .sum(new int[]{0, 1, 2}, false).cast(DataType.BOOL).build();
        var model = ControlFlow.conditional("branch", predicate, Attention.self("left", input, options),
                Attention.self("right", input, options));
        var source = model.source().orElseThrow();
        var tree = source.structure();
        var left = tree.children().get(1);
        var right = tree.children().get(2);
        var marker = left.children().getFirst();
        var sibling = right.children().getFirst().anchor().orElseThrow();
        assertEquals(marker.anchor().orElseThrow().result(), sibling.result());
        var region = left.anchor().orElseThrow().region();
        var from = new ModelStructure.Anchor(region, AuthoredModelEdit.region(source.graph(), region).inputs().getFirst());
        var editedTree = AuthoredModelEdit.editUse(tree, right.useId().orElseThrow(), use ->
                new ModelStructure(use.layer(), List.of(), use.attributes(), use.useId(), use.stateUses(), use.anchor()));
        var wrong = new ModelStructure(marker.layer(), marker.children(), marker.attributes(), marker.useId(),
                marker.stateUses(), Optional.of(sibling));
        editedTree = AuthoredModelEdit.editUse(editedTree, left.useId().orElseThrow(), use ->
                new ModelStructure(use.layer(), List.of(wrong), use.attributes(), use.useId(), use.stateUses(), Optional.of(from)));
        var initial = model.initialState();
        var path = directory.resolve("attention-sibling-marker.synmodel");
        Artifacts.save(path, ModelPreparation.inference(Model.fromSource(AuthoredModelEdit.withStructure(source, editedTree), initial), initial));
        var revision = ModelRevision.open(Artifacts.load(path));
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(left.useId().orElseThrow(), 0, from));
        assertTrue(error.getMessage().contains("input aliases in the selected region"));
    }

    @Test void legacyFluentOpaqueSelfAttentionReopensAsAnEditableLayer() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var legacy = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.BLOCKS, () ->
                Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                        .named("attention").selfAttention(2, options -> options.bias(false)).build());
        var path = directory.resolve("opaque-self-attention.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(path, artifact(legacy)));
        assertEquals("", revision.importDiagnostic());
        assertEquals("SelfAttention", revision.definition().children().getFirst().layer().kind());
        assertEquals(legacy.schema(), revision.build(true).model().orElseThrow().schema());
    }

    @Test void standaloneLearnedPositionsPreservesOptionalInputOrderWhenRebuiltAtANewCapacity() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 4));
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2, 3));
        var mask = new TensorDescriptor(DataType.BOOL, ids.shape());
        var init = InitializationOptions.defaults(41);
        var original = Positions.learned("pos", input, 8, true, true, PrecisionPolicy.FLOAT32, init);
        var file = directory.resolve("learned-positions.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(file, artifact(original)));
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals("LearnedPositions", root.layer().kind());
        assertEquals(List.of(input, ids, mask), root.layer().inputs());

        var configuration = new HashMap<>(root.attributes());
        configuration.put("maxLength", "10");
        var revised = revision.withDefinition(new ModelStructure(root.layer(), root.children(), configuration)).build(false);
        var expected = Positions.learned("pos", input, 10, true, true, PrecisionPolicy.FLOAT32, init);
        assertEquals(artifact(expected).program().inference(), revised.artifact().program().inference());
        var reopened = ModelRevision.open(roundTripRebuilt(file, revised.artifact()));
        assertEquals("LearnedPositions", reopened.definition().layer().kind());
        assertEquals(List.of(input, ids, mask), reopened.definition().layer().inputs());
        assertEquals(Shape.of(10, 4), reopened.build(true).artifact().state().schema().entry("pos/weight").descriptor().shape());
    }

    @Test void standaloneRotaryReopensEditedBaseWithExplicitPositionsAndMaskInOrder() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 3, 4));
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2, 3));
        var mask = new TensorDescriptor(DataType.BOOL, ids.shape());
        var original = Positions.rotaryModel("rotate", input, true, true, 100, PrecisionPolicy.FLOAT32);
        var file = directory.resolve("masked-rotary.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(file, artifact(original)));
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals(List.of(input, ids, mask), root.layer().inputs());

        var configuration = new HashMap<>(root.attributes());
        configuration.put("base", "256");
        var revised = revision.withDefinition(new ModelStructure(root.layer(), root.children(), configuration)).build(true);
        var expected = Positions.rotaryModel("rotate", input, true, true, 256, PrecisionPolicy.FLOAT32);
        assertEquals(artifact(expected).program().inference(), revised.artifact().program().inference());
        var reopened = ModelRevision.open(roundTripRebuilt(file, revised.artifact()));
        assertEquals("RotaryPositions", reopened.definition().layer().kind());
        assertEquals(List.of(input, ids, mask), reopened.definition().layer().inputs());
        assertEquals(256, Double.parseDouble(reopened.definition().attributes().get("base")));
    }

    @Test void namedRotaryLayersRemainIndependentlyEditableAfterReopening() throws IOException {
        var path = directory.resolve("rotary.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(path, artifact(rotaryPair(100, 10_000))));
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals(List.of("first", "second"), root.children().stream().map(n -> n.layer().name()).toList());
        assertTrue(root.children().stream().allMatch(n -> n.layer().kind().equals("RotaryPositions")));

        for (int index = 0; index < 2; index++) {
            var children = new ArrayList<>(root.children());
            var selected = children.get(index);
            var settings = new HashMap<>(selected.attributes());
            settings.put("base", "256");
            children.set(index, new ModelStructure(selected.layer(), selected.children(), settings));
            var edited = revision.withDefinition(new ModelStructure(root.layer(), children, root.attributes())).build(true);
            var expected = index == 0 ? rotaryPair(256, 10_000) : rotaryPair(100, 256);
            assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());
            var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
            assertEquals("", reopened.importDiagnostic());
            assertEquals(expected.structure(), reopened.definition());
        }
    }

    @Test void authoredLearnedPositionsKeepsPortIdentityAndUsesTheStoredSeedAfterResizing() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 4));
        var options = InitializationOptions.defaults(41);
        var model = Positions.learned("pos", input, 8, true, true, PrecisionPolicy.FLOAT32, options);
        var path = directory.resolve("authored-learned-positions.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(path));
        var prior = revision.authoredSource().orElseThrow();
        var id = prior.structure().useId().orElseThrow();
        assertSame(revision, revision.withPositionCapacity(id, 8));
        assertThrows(IllegalArgumentException.class, () -> revision.withPositionCapacity(id, 0));
        var built = revision.withPositionCapacity(id, 10).build(true);
        assertEquals(List.of("pos/weight"), built.initialized().stream().map(StateEntry::name).toList());
        Artifacts.save(path, built.artifact());
        var saved = Artifacts.load(path);
        var after = ModelRevision.open(saved).authoredSource().orElseThrow();
        assertEquals(prior.inputs(), after.inputs());
        assertEquals(prior.structure().useId(), after.structure().useId());
        assertEquals(prior.stateSlots(), after.stateSlots());
        var expected = Positions.learned("pos", input, 10, true, true, PrecisionPolicy.FLOAT32, options);
        assertEquals(-1L, expected.initialState().data("pos/weight").mismatch(saved.state().data("pos/weight")));
    }

    @Test void cannotShrinkUnmaskedAutomaticPositionsBelowTheirKnownSequenceLength() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 4));
        for (boolean mask : new boolean[]{false, true}) {
            var model = Positions.learned("pos", input, 8, false, mask, PrecisionPolicy.FLOAT32, InitializationOptions.defaults(41));
            var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
            var id = revision.definition().useId().orElseThrow();
            if (mask) {
                var rebuilt = revision.withPositionCapacity(id, 2).build(true).artifact();
                assertEquals(Shape.of(2, 4), rebuilt.state().schema().entry("pos/weight").descriptor().shape());
            } else {
                var error = assertThrows(IllegalArgumentException.class, () -> revision.withPositionCapacity(id, 2));
                assertTrue(error.getMessage().contains("automatic position count"));
            }
        }
    }

    @Test void cannotReconnectAPositionInletWhoseSanitizedIdsAreConsumedByAnotherUse() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 4));
        var bt = Shape.of(1, 2);
        var ids = new TensorDescriptor(DataType.INT64, bt);
        var mask = new TensorDescriptor(DataType.BOOL, bt);
        var model = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                .input("positions", ids).input("replacement", ids).input("valid", mask)
                .named("first").rotaryPositions(100, "positions", "valid")
                .named("second").rotaryPositions(10_000, "positions", null).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var sanitized = source.graph().nodes().stream().filter(node -> node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Mul && source.graph().value(node.outputs().getFirst()).descriptor().equals(ids))
                .findFirst().orElseThrow().outputs().getFirst();
        var uses = revision.definition().children();
        var linked = revision.withOperand(uses.getLast().useId().orElseThrow(), 1, new ModelStructure.Anchor(List.of(), sanitized));
        var replacement = source.inputs().stream().filter(port -> port.name().equals("replacement")).findFirst().orElseThrow();
        var error = assertThrows(IllegalArgumentException.class, () -> linked.withOperand(uses.getFirst().useId().orElseThrow(),
                1, new ModelStructure.Anchor(List.of(), source.graph().inputs().get(replacement.graphInputIndex()))));
        assertTrue(error.getMessage().contains("independently observed"));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void cannotReconnectToAnIdenticalLocalInletIdFromTheSiblingBranch(boolean omitInputs) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 4));
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(1, 2));
        var predicate = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                .input("positions", ids).input("replacement", ids)
                .sum(new int[]{0, 1, 2, 3}, false).cast(DataType.BOOL).build();
        var model = ControlFlow.conditional("branch", predicate, rotaryWithSparePort(input, ids, 100),
                rotaryWithSparePort(input, ids, 10_000));
        var source = model.source().orElseThrow();
        var tree = source.structure();
        var left = tree.children().get(1).children().getFirst();
        var right = tree.children().get(2).children().getFirst();
        var move = left.children().get(1);
        var sibling = right.children().get(1);
        var wrong = sibling.anchor().orElseThrow();
        assertEquals(move.anchor().orElseThrow().result(), wrong.result());
        var decorated = AuthoredModelEdit.editUse(tree, right.useId().orElseThrow(), use ->
                new ModelStructure(use.layer(), List.of(use.children().getFirst()), use.attributes(),
                        use.useId(), use.stateUses(), use.anchor()));
        decorated = AuthoredModelEdit.editUse(decorated, move.useId().orElseThrow(), use ->
                new ModelStructure(use.layer(), use.children(), use.attributes(), use.useId(), use.stateUses(), Optional.of(wrong)));
        if (omitInputs) decorated = AuthoredModelEdit.editUse(decorated, left.useId().orElseThrow(), use -> {
            var layer = use.layer();
            return new ModelStructure(new LayerInfo(layer.name(), layer.kind(), List.of(), layer.outputs(), layer.stateNames()),
                    use.children(), use.attributes(), use.useId(), use.stateUses(), use.anchor());
        });
        var initial = model.initialState();
        var edited = Model.fromSource(AuthoredModelEdit.withStructure(source, decorated), initial);
        var path = directory.resolve("misplaced-position-marker.synmodel");
        Artifacts.save(path, ModelPreparation.inference(edited, initial));
        var revision = ModelRevision.open(Artifacts.load(path));
        var selected = left.anchor().orElseThrow().region();
        var spare = AuthoredModelEdit.region(source.graph(), selected).inputs().get(2);
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(left.useId().orElseThrow(), 1,
                new ModelStructure.Anchor(selected, spare)));
        assertTrue(error.getMessage().contains("inlet aliases in the selected region"));
    }

    private static Model rotaryWithSparePort(TensorDescriptor input, TensorDescriptor ids, double base) {
        return Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                .input("positions", ids).input("replacement", ids).named("rotate").rotaryPositions(base, "positions", null).build();
    }

    @Test void settingDisplayedBaseStillChecksTheSavedNativeFrequency() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 4));
        var model = Positions.rotaryModel("rotate", input, false, false, 100, PrecisionPolicy.FLOAT32);
        var source = model.source().orElseThrow();
        var use = source.structure();
        var options = new HashMap<>(use.attributes());
        options.put("base", "10000.0");
        var forged = new ModelStructure(use.layer(), use.children(), options, use.useId(), use.stateUses(), use.anchor());
        var initial = model.initialState();
        var path = directory.resolve("mismatched-position-base.synmodel");
        Artifacts.save(path, ModelPreparation.inference(Model.fromSource(AuthoredModelEdit.withStructure(source, forged), initial), initial));
        var revision = ModelRevision.open(Artifacts.load(path));
        var id = use.useId().orElseThrow();
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withRotaryBase(id, 10_000));
        assertTrue(error.getMessage().contains("does not match the saved base"));
        var actual = ModelRevision.open(ModelPreparation.inference(model, initial));
        assertSame(actual, actual.withRotaryBase(id, 100));
    }

    @Test void legacyConditionalWithAnOpaqueRotaryBranchReopensAsEditableLayers() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 4));
        var baseline = LegacyModelTrace.evaluate(LegacyModelTrace.Mode.POSITIONS, () -> {
            var predicate = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32)
                    .named("nonzero").sum(new int[]{0, 1, 2, 3}, false).cast(DataType.BOOL).build();
            var rotated = Positions.rotaryModel("rotate", input, false, false, 100, PrecisionPolicy.FLOAT32);
            var identity = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT32).named("unchanged").identity().build();
            return ControlFlow.conditional("branch", predicate, rotated, identity);
        });
        var path = directory.resolve("legacy-conditional-rotary.synmodel");
        var saved = roundTripLegacy(path, artifact(baseline));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        assertEquals("Conditional", revision.definition().layer().kind());
        assertEquals("RotaryPositions", revision.definition().children().get(1).layer().kind());
        assertTrue(revision.build(true).model().isPresent());
    }

    private static Model rotaryPair(double firstBase, double secondBase) {
        return Model.builder().input(DataType.FLOAT32, 1, 2, 3, 4)
                .input("positions", new TensorDescriptor(DataType.INT64, Shape.of(1, 3)))
                .named("first").rotaryPositions(firstBase)
                .named("second").rotaryPositions(secondBase, "positions", null).build();
    }

    @Test void groupAndInstanceNormRemainIndependentlyEditableAfterReopening() throws IOException {
        var model = channelNormPair(2, .003, .007);
        var path = directory.resolve("channel-normalization.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(path, artifact(model)));
        assertEquals("", revision.importDiagnostic());

        var root = revision.definition();
        var steps = root.children();
        assertEquals(model.layers(), steps.stream().map(ModelStructure::layer).toList());
        assertEquals("2", steps.getFirst().attributes().get("groups"));
        assertEquals("0.003", steps.getFirst().attributes().get("epsilon"));
        assertEquals("0.007", steps.getLast().attributes().get("epsilon"));

        for (int index = 0; index < 2; index++) {
            var children = new ArrayList<>(steps);
            var selected = children.get(index);
            var settings = new HashMap<>(selected.attributes());
            settings.put("epsilon", "0.125");
            if (index == 0) settings.put("groups", "3");
            children.set(index, new ModelStructure(selected.layer(), selected.children(), settings));
            var edited = revision.withDefinition(new ModelStructure(root.layer(), children, root.attributes())).build(true);
            var expected = index == 0 ? channelNormPair(3, .125, .007) : channelNormPair(2, .003, .125);
            assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());
        }
    }

    private static Model channelNormPair(long groups, double groupEpsilon, double instanceEpsilon) {
        return Model.builder().input(DataType.FLOAT32, 2, 6, 3)
                .named("grouped").groupNorm(groups, groupEpsilon)
                .named("per-channel").instanceNorm(instanceEpsilon).build();
    }

    @Test void encoderOptionsAndNamedMaskSurviveSaveAndReopen() throws IOException {
        var mask = new TensorDescriptor(DataType.BOOL, Shape.of(1, 3));
        var model = Model.builder().input(DataType.FLOAT32, 1, 3, 4).input("tokenMask", mask)
                .named("encoder").transformerEncoder(2, 7, options -> options
                        .normalization(TransformerNormalization.RMS_NORM).feedForward(FeedForward.Activation.SWIGLU)
                        .attentionDropout(.125).paddingMask(true), "tokenMask").build();
        var original = artifact(model);
        var path = directory.resolve("encoder.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(path, original));
        assertEquals("", revision.importDiagnostic());

        var encoder = revision.definition().children().getFirst();
        assertEquals("encoder", encoder.layer().name());
        var attributes = encoder.attributes();
        assertEquals("RMS_NORM", attributes.get("normalization"));
        assertEquals("SWIGLU", attributes.get("feedForward"));
        assertEquals("0.125", attributes.get("attentionDropout"));
        assertEquals("true", attributes.get("paddingMask"));
        assertEquals("previous", attributes.get("input/0"));
        assertEquals("tokenMask", attributes.get("input/1"));
        assertEquals(mask, encoder.layer().inputs().get(1));
        var rebuilt = revision.build(true).artifact().program();
        assertEquals(encoder, rebuilt.structure().orElseThrow().children().getFirst());
        assertEquals(original.program().inference(), rebuilt.inference());
    }

    private static Model spatialModel() {
        return Model.builder().input(DataType.FLOAT32, 1, 4, 11, 15)
                .named("conv").conv2d(6, 2, 3, new Conv2dAttrs(1, 2, 1, 0, 2, 1, 2), false)
                .named("max").maxPool2d(new MaxPool2dAttrs(2, 3, 2, 1, 0, 1, 1, 2, true))
                .named("avg").averagePool2d(new AveragePool2dAttrs(2, 1, 1, 2, 1, 0, 2, 1, false))
                .named("up").convTranspose(4, new TransposedConvolution(List.of(
                        new TransposedConvolution.Axis(2, 1, 1, 0, 1, -1, 2),
                        new TransposedConvolution.Axis(1, 2, 0, 1, 0, -1, 3)), PoolPadding.EXPLICIT, 2, true))
                .build();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void opensAndRebuildsSpatialLayersWithNamedOrLegacyGeometry(boolean legacy) throws IOException {
        var path = directory.resolve("spatial.synmodel");
        var current = artifact(spatialModel());
        if (legacy) {
            try (var fixture = getClass().getResourceAsStream("/legacy/nn-spatial.synmodel")) {
                Files.copy(fixture, path);
            }
        } else LegacyV22Fixture.save(path, current);
        var saved = ArtifactMigration.load(path);
        for (var layer : saved.program().structure().orElseThrow().children())
            assertEquals(legacy, layer.attributes().containsKey("configuration"), layer.layer().name());

        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var layers = revision.definition().children();
        assertEquals(List.of("conv", "max", "avg", "up"), layers.stream().map(n -> n.layer().name()).toList());
        assertEquals("2", layers.get(0).attributes().get("strideWidth"));
        assertEquals("true", layers.get(1).attributes().get("ceilMode"));
        assertEquals("2", layers.get(2).attributes().get("dilationHeight"));
        assertEquals("1", layers.get(3).attributes().get("axis.0.outputPadding"));
        assertEquals("3", layers.get(3).attributes().get("axis.1.kernel"));
        var rebuilt = revision.build(true).artifact();
        var expectedUses = current.program().structure().orElseThrow().children();
        var rebuiltUses = rebuilt.program().structure().orElseThrow().children();
        assertEquals(expectedUses.stream().map(ModelStructure::layer).toList(), rebuiltUses.stream().map(ModelStructure::layer).toList());
        for (int i = 1; i <= 2; i++) {
            var window = rebuiltUses.get(i);
            expectedUses.get(i).attributes().forEach((key, value) -> {
                if (!key.equals("poolingPrecision"))
                    assertEquals(value, window.attributes().get(key), window.layer().name() + "." + key);
            });
        }
        assertEquals(saved.program().inference(), rebuilt.program().inference());
        for (var entry : saved.state().schema().entries())
            assertEquals(-1, saved.state().data(entry.name()).mismatch(rebuilt.state().data(entry.name())));
    }

    @ParameterizedTest
    @CsvSource({"global-max-pool-1d, globalMaxPool1d, BFLOAT16",
            "global-max-pool-2d, globalMaxPool2d, BFLOAT16",
            "global-max-pool-3d, globalMaxPool3d, BFLOAT16",
            "global-average-pool-1d-bf16, globalAveragePool1d, BFLOAT16",
            "global-average-pool-2d-bf16, globalAveragePool2d, BFLOAT16",
            "global-average-pool-2d-mixed-bf16, globalAveragePool2d, FLOAT32",
            "global-average-pool-3d-mixed-bf16, globalAveragePool3d, FLOAT32"})
    void legacyGlobalPoolKeepsItsOutputTypeAfterRenaming(String fixture, String kind, DataType outputType) throws IOException {
        var saved = legacyLayerArtifact(fixture);
        assertFalse(saved.program().structure().orElseThrow().attributes().containsKey("precision"));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var layer = root.layer();
        assertEquals("summary", layer.name());
        assertEquals(kind, layer.kind());
        assertEquals(DataType.BFLOAT16, layer.inputs().getFirst().dataType());
        var expected = new TensorDescriptor(outputType, Shape.of(2, 3));
        assertEquals(List.of(expected), layer.outputs());

        var renamed = new LayerInfo("encoder/summary", kind, layer.inputs(), layer.outputs(), layer.stateNames());
        var edited = revision.withDefinition(new ModelStructure(renamed, List.of(), root.attributes())).build(true);
        assertEquals(expected, edited.model().orElseThrow().outputDescriptor());
        assertEquals(saved.program().inference(), edited.artifact().program().inference());
        var path = directory.resolve("renamed.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        assertEquals(renamed, reopened.definition().layer());
        assertEquals(saved.program().inference(), reopened.build(true).artifact().program().inference());
    }

    @Test void legacyLayersWindowPoolReopensWithEditableStrideAndPreparedPrecision() throws IOException {
        var saved = legacyLayerArtifact("layers-average-pool-1d");
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 5));
        assertEquals(List.of(input), root.layer().inputs());
        assertEquals("FLOAT64", root.attributes().get("precision"));
        assertEquals(1, root.children().size());
        var pool = root.children().getFirst();
        assertEquals("encoder/pool", pool.layer().name());
        assertEquals("AveragePool1d", pool.layer().kind());
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT64, input.shape())), pool.layer().inputs());
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1, 3))), pool.layer().outputs());
        assertEquals("2", pool.attributes().get("strideWidth"));
        assertEquals("true", pool.attributes().get("ceilMode"));
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var attributes = new HashMap<>(pool.attributes());
        attributes.put("strideWidth", "1");
        var changed = new ModelStructure(pool.layer(), pool.children(), attributes);
        var edited = revision.withDefinition(new ModelStructure(root.layer(), List.of(changed), root.attributes())).build(true);
        var expected = Model.builder().input(input).precision(PrecisionPolicy.FLOAT64).named("encoder/pool")
                .averagePool1d(new AveragePool1dAttrs(2, 1, 0, 1, true)).build();
        assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());
        var path = directory.resolve("edited-pool.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        assertEquals(expected.outputDescriptor(), reopened.definition().layer().outputs().getFirst());
        var reopenedPool = reopened.definition().children().getFirst();
        assertEquals("1", reopenedPool.attributes().get("strideWidth"));
        assertEquals("true", reopenedPool.attributes().get("ceilMode"));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void windowPoolingKeepsItsGeometryAndPrecisionAfterReopening(boolean ceilMode) throws IOException {
        var line = Shape.of(1, 1, 6);
        var plane = Shape.of(1, 1, 8, 6);
        var volume = Shape.of(1, 1, 5, 8, 6);
        int width = ceilMode ? 3 : 2;
        int height = ceilMode ? 4 : 3;
        var one = Map.of("ceilMode", Boolean.toString(ceilMode),
                "kernelWidth", "2", "strideWidth", "3", "paddingWidth", "1", "dilationWidth", "2");
        var two = new HashMap<>(one);
        two.putAll(Map.of("kernelHeight", "3", "strideHeight", "2", "paddingHeight", "0", "dilationHeight", "1"));
        var three = new HashMap<>(two);
        three.putAll(Map.of("kernelDepth", "2", "strideDepth", "1", "paddingDepth", "1", "dilationDepth", "3"));

        assertWindowPool("MaxPool1d", line, Shape.of(1, 1, width), one,
                b -> b.maxPool1d(new MaxPool1dAttrs(2, 3, 1, 2, ceilMode)));
        assertWindowPool("AveragePool1d", line, Shape.of(1, 1, width), one,
                b -> b.averagePool1d(new AveragePool1dAttrs(2, 3, 1, 2, ceilMode)));
        assertWindowPool("MaxPool2d", plane, Shape.of(1, 1, height, width), two,
                b -> b.maxPool2d(new MaxPool2dAttrs(3, 2, 2, 3, 0, 1, 1, 2, ceilMode)));
        assertWindowPool("AveragePool2d", plane, Shape.of(1, 1, height, width), two,
                b -> b.averagePool2d(new AveragePool2dAttrs(3, 2, 2, 3, 0, 1, 1, 2, ceilMode)));
        assertWindowPool("MaxPool3d", volume, Shape.of(1, 1, 4, height, width), three,
                b -> b.maxPool3d(new MaxPool3dAttrs(2, 3, 2, 1, 2, 3, 1, 0, 1, 3, 1, 2, ceilMode)));
        assertWindowPool("AveragePool3d", volume, Shape.of(1, 1, 4, height, width), three,
                b -> b.averagePool3d(new AveragePool3dAttrs(2, 3, 2, 1, 2, 3, 1, 0, 1, 3, 1, 2, ceilMode)));
    }

    private void assertWindowPool(String kind, Shape inputShape, Shape outputShape, Map<String, String> attributes,
                                  UnaryOperator<ModelBuilder> append) throws IOException {
        var input = Tensor.input(DataType.FLOAT32, inputShape);
        var expected = new TensorDescriptor(DataType.FLOAT32, outputShape);
        var exact = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.FLOAT64).named("window");
        assertEquals(expected, append.apply(exact).build().forward(input).descriptor(), kind);
        var prepared = Model.builder().input(input.descriptor()).precision(PrecisionPolicy.FLOAT64).named("window");
        var layer = append.apply(prepared).build();
        assertTrue(layer.schema().entries().isEmpty(), kind);
        assertEquals(input.descriptor(), layer.inputDescriptor(), kind);
        assertEquals(layer.outputDescriptor(), layer.forward(input).descriptor(), kind);
        assertEquals(new TensorDescriptor(DataType.FLOAT64, outputShape), layer.outputDescriptor(), kind);

        var wide = Tensor.input(DataType.FLOAT64, inputShape);
        var builder = Model.builder().inputExact(wide.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("narrow").cast(DataType.FLOAT32).named("window");
        var model = append.apply(builder).build();
        assertEquals(expected, model.forward(wide).descriptor(), kind);
        var path = directory.resolve(kind + ".synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var saved = Artifacts.load(path);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic(), kind);
        var window = revision.definition().children().getLast();
        assertEquals("window", window.layer().name());
        assertEquals(kind, window.layer().kind());
        var wired = new HashMap<>(attributes);
        wired.put("poolingPrecision", "FLOAT64");
        assertEquals(wired, window.attributes(), kind);
        var source = revision.authoredSource().orElseThrow();
        var cast = revision.definition().children().getFirst();
        assertEquals(List.of(cast.anchor().orElseThrow().result()), new AuthoredPorts(source.graph()).inputs(window));
        var rebuilt = revision.build(true);
        assertEquals(expected, rebuilt.model().orElseThrow().forward(wide).descriptor(), kind);
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference(), kind);
    }

    @ParameterizedTest
    @CsvSource({"gather,gather,axis,-1", "gather-elements,gatherElements,axis,-1",
            "gather-nd,gatherNd,batchDimensions,1"})
    void legacyGatherKeepsPositionalInputsAfterEditing(String fixture, String kind, String attribute,
                                                       String originalValue) throws IOException {
        var saved = legacyLayerArtifact(fixture);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals(kind, root.layer().kind());
        assertEquals(originalValue, root.attributes().get(attribute));
        assertFalse(root.attributes().containsKey("input/1"));
        var data = new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 3));
        var indices = new TensorDescriptor(kind.equals("gatherNd") ? DataType.INT32 : DataType.INT64, Shape.of(2, 1));
        assertEquals(List.of(data, indices), root.layer().inputs());
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var attributes = new HashMap<>(root.attributes());
        attributes.put(attribute, "0");
        var edited = revision.withDefinition(new ModelStructure(root.layer(), List.of(), attributes)).build(true);
        var builder = Model.builder().inputExact(data).precision(PrecisionPolicy.FLOAT64).input("ids", indices).named("lookup");
        var expected = switch (kind) {
            case "gather" -> builder.gather("ids", 0).build();
            case "gatherElements" -> builder.gatherElements("ids", 0).build();
            case "gatherNd" -> builder.gatherNd("ids", 0).build();
            default -> throw new AssertionError(kind);
        };
        assertNotEquals(saved.program().inference(), edited.artifact().program().inference());
        assertEquals(artifact(expected).program().inference(), edited.artifact().program().inference());
        var file = directory.resolve("edited.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(file, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        assertEquals(expected.layers().getFirst(), reopened.definition().layer());
        assertEquals(attributes, reopened.definition().attributes());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void multiInputStackKeepsBothGatherInputsAfterEditingItsAxis(boolean nested) throws IOException {
        var data = Tensor.input(DataType.BFLOAT16, Shape.of(3, 3));
        var ids = Tensor.input(DataType.INT64, Shape.of(3));
        var inputs = List.of(data, ids);
        var rows = Model.builder().input(data.descriptor()).input("ids", ids.descriptor()).gather("ids", 0).build();
        var columns = Model.builder().input(data.descriptor()).input("ids", ids.descriptor()).gather("ids", 1).build();
        var stacked = Merging.stack("joined", 0, List.of(
                new Merging.Branch("rows", rows), new Merging.Branch("columns", columns)));
        var original = nested ? Model.builder().inputExact(data.descriptor()).input("indices", ids.descriptor())
                .then("stage", stacked, "indices").build() : stacked;
        var path = directory.resolve("stack.synmodel");
        var revision = ModelRevision.open(roundTripLegacy(path, artifact(original)));
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var join = nested ? root.children().getFirst() : root;
        assertEquals("Merging", join.layer().kind());
        assertEquals("0", join.attributes().get("axis"));

        var attributes = new HashMap<>(join.attributes());
        attributes.put("axis", "-1");
        var changed = new ModelStructure(join.layer(), join.children(), attributes);
        var edited = revision.withDefinition(nested ? new ModelStructure(root.layer(), List.of(changed), root.attributes())
                : changed).build(true);
        var reopened = ModelRevision.open(roundTripRebuilt(path, edited.artifact()));
        assertEquals("", reopened.importDiagnostic());
        var restored = nested ? reopened.definition().children().getFirst() : reopened.definition();
        assertEquals(join.layer().name(), restored.layer().name());
        assertEquals("-1", restored.attributes().get("axis"));
        if (nested) assertEquals("indices", restored.attributes().get("input/1"));
        var output = reopened.build(true).model().orElseThrow().forward(inputs).getFirst();
        assertEquals(Shape.of(3, 3, 2), output.descriptor().shape());
        var stack = output.provenance().orElseThrow().producer();
        assertEquals(new IndexOperation.Stack(-1), stack.operation());
        assertEquals(2, stack.inputs().size());
        for (int axis = 0; axis < 2; axis++) {
            var gather = stack.inputs().get(axis).provenance().orElseThrow().producer();
            assertEquals(new IndexOperation.Gather(axis), gather.operation());
            assertEquals(inputs, gather.inputs());
        }
    }

    @Test void legacyWiredGathersKeepTheirReorderedAndSharedIndexPorts() throws IOException {
        var saved = legacyLayerArtifact("wired-gathers");
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var rebuilt = revision.build(true);
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
        var root = rebuilt.model().orElseThrow().structure();
        assertEquals("Wired", root.layer().kind());
        assertEquals(List.of(DataType.INT32, DataType.BFLOAT16, DataType.INT64),
                root.layer().inputs().stream().map(TensorDescriptor::dataType).toList());
        assertEquals(List.of("gather", "gatherElements", "gatherNd"),
                root.children().stream().map(n -> n.layer().kind()).toList());
        assertEquals(List.of("in:1", "in:1", "in:1"),
                root.children().stream().map(n -> n.attributes().get("input/0")).toList());
        assertEquals(List.of("in:2", "in:2", "in:0"),
                root.children().stream().map(n -> n.attributes().get("input/1")).toList());
    }

    @Test void olderSequencesRecoverSharedIndicesFromLayerWiring() {
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(1));
        var model = Model.builder().input(INPUT).input("ids", indices)
                .gather("ids", -1).gather("ids", -1).build();
        var root = model.structure();
        var legacy = new ModelStructure(root.layer(), root.children(), Map.of("precision", "FLOAT32"));
        var saved = artifact(model.withInspection(model.layers(), legacy));
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var rebuilt = revision.build(true);
        assertEquals(List.of(INPUT, indices), rebuilt.model().orElseThrow().inputDescriptors());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }

    @Test void olderLstmScanReopensWithEditableDirectionAndSharedLengths() throws IOException {
        var path = directory.resolve("scan.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/nn-lstm-scan.synmodel")) {
            Files.copy(fixture, path);
        }
        var saved = ArtifactMigration.load(path);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        assertEquals(List.of("LSTMScan", "FinalHidden"), root.children().stream().map(n -> n.layer().kind()).toList());
        var rebuilt = revision.build(true);
        var state = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 1)),
                new TensorDescriptor(DataType.INT64, Shape.of(2)), state, state),
                rebuilt.model().orElseThrow().inputDescriptors());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());

        var scan = root.children().getFirst();
        var attributes = new HashMap<>(scan.attributes());
        attributes.put("direction", "REVERSE");
        var reverse = new ModelStructure(scan.layer(), scan.children(), attributes);
        var edited = revision.withDefinition(new ModelStructure(root.layer(), List.of(reverse, root.children().getLast()),
                root.attributes())).build(true);
        assertEquals("REVERSE", edited.model().orElseThrow().structure().children().getFirst().attributes().get("direction"));
        assertNotEquals(saved.program().inference(), edited.artifact().program().inference());
    }

    @Test void olderStackedRnnAndGruScansReopenWithOneLengthsPort() throws IOException {
        var path = directory.resolve("stacked.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/nn-stacked-scans.synmodel")) {
            Files.copy(fixture, path);
        }
        var saved = ArtifactMigration.load(path);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var children = revision.definition().children();
        assertEquals(List.of("LSTM", "RNNScan", "GRUScan", "FinalHidden"),
                children.stream().map(node -> node.layer().kind()).toList());
        var rebuilt = revision.build(true);
        var model = rebuilt.model().orElseThrow();
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 1)),
                new TensorDescriptor(DataType.INT64, Shape.of(2)), new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2))),
                model.inputDescriptors());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
        for (String name : model.parameters()) {
            assertEquals(-1, saved.state().data(name).mismatch(rebuilt.artifact().state().data(name)), name);
        }
    }

    @Test void cellsAndBidirectionalModelsReopenWithTheirNamedPortsAndParameters() {
        var step = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var sequence = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3));
        var policy = PrecisionPolicy.FLOAT32;
        var init = InitializationOptions.defaults(17);
        var initial = RecurrentInitialState.INPUT;
        var lengths = SequenceLengths.SHARED_INPUT;
        for (var model : List.of(
                Recurrent.rnnCell("step/rnn", step, 2, policy, init),
                Recurrent.gruCell("step/gru", step, 2, policy, init),
                Recurrent.lstmCell("step/lstm", step, 2, policy, init),
                Recurrent.bidirectionalRnn("encoder/rnn", sequence, 2, initial, lengths, policy, init),
                Recurrent.bidirectionalGru("encoder/gru", sequence, 2, initial, lengths, policy, init),
                Recurrent.bidirectionalLstm("encoder/lstm", sequence, 2, initial, lengths, policy, init))) {
            var saved = artifact(model);
            var revision = ModelRevision.open(saved);
            assertEquals("", revision.importDiagnostic());
            assertEquals(model.structure().layer(), revision.definition().layer());
            var rebuilt = revision.build(true);
            assertEquals(model.structure().layer(), rebuilt.model().orElseThrow().structure().layer());
            assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
            for (String name : model.parameters()) {
                assertEquals(-1, saved.state().data(name).mismatch(rebuilt.artifact().state().data(name)), name);
            }
        }
    }

    @Test void olderBidirectionalLstmReopensAndCanSwitchToZeroInitialStates() throws IOException {
        var path = directory.resolve("bidirectional-lstm.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/nn-bidirectional-lstm.synmodel")) {
            Files.copy(fixture, path);
        }
        var saved = ArtifactMigration.load(path);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var root = revision.definition();
        var layer = root.layer();
        assertEquals("encoder/bidir", layer.name());
        assertEquals("BidirectionalLSTM", layer.kind());
        assertEquals(6, layer.inputs().size());
        assertEquals("INPUT", root.attributes().get("initialState"));
        assertEquals(saved.program().inference(), revision.build(true).artifact().program().inference());

        var inputs = layer.inputs().subList(0, 2); // features and shared lengths
        var zero = new LayerInfo(layer.name(), layer.kind(), inputs, layer.outputs(), layer.stateNames());
        var attributes = new HashMap<>(root.attributes());
        attributes.put("initialState", "ZERO");
        var edited = revision.withDefinition(new ModelStructure(zero, root.children(), attributes)).build(true);
        var model = edited.model().orElseThrow();
        assertEquals(inputs, model.inputDescriptors());
        assertEquals(layer.outputs(), model.outputDescriptors());
        assertEquals("", ModelRevision.open(edited.artifact()).importDiagnostic());
        for (String name : model.parameters()) {
            assertEquals(-1, saved.state().data(name).mismatch(edited.artifact().state().data(name)), name);
        }
    }

    @Test void legacyLastTimeStepAcceptsAnEquivalentAbsoluteIndexOnly() {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 1, 1));
        var declared = Model.builder().inputExact(descriptor).lastTimeStep().build();
        var last = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(data.getFirst().select(0, 2)))
                .withInspection(declared.layers(), declared.structure());
        var first = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(data.getFirst().select(0, 0)))
                .withInspection(declared.layers(), declared.structure());
        assertEquals("Sequential", ModelRevision.open(artifact(last)).definition().layer().kind());
        assertEquals("Captured", ModelRevision.open(artifact(first)).definition().layer().kind());
    }

    @Test void nativeFluentDeclarationsReopenWithTheirGeometryAndOptions() {
        var models = List.of(
                Model.builder().input(DataType.FLOAT32, 1, 4, 29)
                        .conv1d(6, 3, new Conv1dAttrs(2, 1, 2, 2), false).maxPool1d(2)
                        .averagePool1d(new AveragePool1dAttrs(3, 1, 1, 2, true)).build(),
                Model.builder().input(DataType.FLOAT32, 1, 4, 7, 8, 9)
                        .conv3d(6, 2, 3, 4, new Conv3dAttrs(1, 2, 1, 0, 1, 2, 2, 1, 1, 2), false)
                        .averagePool3d(2, 2, 2)
                        .maxPool3d(new MaxPool3dAttrs(1, 2, 2, 1, 2, 1, 0, 1, 1, 1, 1, 2, true)).build(),
                Model.builder().input(INPUT).identity().elu(.25).geluTanhApproximation().logSoftmax(-1)
                        .pad(new long[] {0, 1}, new long[] {0, 2}, ScalarValue.float32(-.75f))
                        .sum(0, true).build(),
                Model.builder().input(INPUT).topKValues(2, -1).build(),
                Model.builder().input(INPUT).topKIndices(2, -1).build(),
                Model.builder().input(DataType.FLOAT32, 2, 1, 4)
                        .lstm(new RecurrentOptions(4, SequenceLengths.SHARED_INPUT)).finalHidden().build());
        assertAll(models.stream().map(model -> () -> {
            var revision = ModelRevision.open(artifact(model));
            assertEquals("", revision.importDiagnostic(), model.structure().children().toString());
            assertEquals(model.outputDescriptors(), revision.build(true).model().orElseThrow().outputDescriptors());
        }));
    }

    @Test void revisingTheHeadRetainsTheBackboneAndBuildsFreshTraining() throws IOException {
        var original = artifact(Model.builder().input(INPUT).named("body").linear(4).relu().named("head").linear(2).build());
        var description = new ModelMetadata("backbone", "predictor", "", "", 0, "", Map.of(), "", Map.of());
        var base = new ModelArtifact(original.program().withPortNames(List.of("features"), List.of("scores"))
                .withMetadata(description), original.state());
        Path inputFile = directory.resolve("source.synmodel");
        var draft = ModelRevision.open(roundTripLegacy(inputFile, base));
        assertEquals("Sequential", draft.definition().layer().kind(), draft.importDiagnostic());
        var children = new ArrayList<>(draft.definition().children());
        var head = children.getLast();
        children.set(children.size() - 1, new ModelStructure(head.layer(), head.children(), Map.of("outFeatures", "3", "bias", "true")));
        var built = draft.withDefinition(new ModelStructure(draft.definition().layer(), children, draft.definition().attributes())).build(true);
        assertEquals(List.of("body/bias", "body/weight"), built.retained().stream().map(entry -> entry.name()).toList());
        assertEquals(List.of("head/bias", "head/weight"), built.initialized().stream().map(entry -> entry.name()).toList());
        assertEquals(-1, base.state().data("body/weight").mismatch(built.artifact().state().data("body/weight")));
        assertEquals(Shape.of(2, 3), built.model().orElseThrow().outputDescriptor().shape());
        assertTrue(built.artifact().program().training().isEmpty());

        var objective = new AdamW(.001, .9, .999, 1e-8, .01);
        var prepared = built.prepareTraining(0, built.model().orElseThrow().outputDescriptor(),
                (prediction, target) -> prediction.meanSquaredError(target, LossReduction.NONE), objective, true);
        Path saved = directory.resolve("new.synmodel");
        var loaded = roundTripRebuilt(saved, prepared);
        assertEquals(base.program().portNames(), built.artifact().program().portNames());
        assertEquals(Optional.of(description), built.artifact().program().metadata());
        assertEquals(built.artifact().program(), loaded.inferenceOnly().program());
        assertEquals(List.of("loss"), loaded.program().evaluation().orElseThrow().metrics());
        assertEquals(List.of("loss"), loaded.program().training().orElseThrow().metrics());
        assertEquals(objective, loaded.program().training().orElseThrow().optimizer());
        assertEquals(-1, base.state().data("body/weight").mismatch(loaded.state().data("body/weight")));
        var reopened = ModelRevision.open(loaded);
        assertEquals("", reopened.importDiagnostic());
        assertEquals(Shape.of(2, 3), reopened.build(true).model().orElseThrow().outputDescriptor().shape());
        assertEquals(base.program(), ArtifactMigration.load(inputFile).program());
    }

    @Test void legacyInitializationReproducesBothRecurrentWeightsAndBiasByteForByte() throws IOException {
        // Saved with Layers.Options at 226d66f8.
        var saved = legacyLayerArtifact("custom-initialization");
        var revision = ModelRevision.open(saved);
        assertEquals("RNNCell", revision.definition().layer().kind(), revision.importDiagnostic());

        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        var options = new InitializationOptions(7391L, Initializers.kaimingReluUniform(), Initializers.uniform(0.25, 0.75));
        var cell = Recurrent.rnnCell("cell", input, 3, PrecisionPolicy.FLOAT32, options);
        var direct = cell.initialState();
        var rebuilt = revision.build(false).artifact().state();
        for (String name : List.of("cell/inputWeight", "cell/hiddenWeight", "cell/bias")) {
            var original = saved.state().data(name);
            assertEquals(-1L, original.mismatch(direct.data(name)), name);
            assertEquals(-1L, original.mismatch(rebuilt.data(name)), name);
        }
    }

    @Test void embeddingAndLinearInitializersSurviveReopeningAndRespectStateReuse() throws IOException {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var base = artifact(Model.builder().input(ids).named("embedding").embedding(3, 2).named("head").linear(1).build());
        var revision = ModelRevision.open(base);
        var root = revision.definition();
        var embedding = root.children().getFirst();
        var attributes = new HashMap<>(embedding.attributes());
        attributes.put("initialization.weights", "constant 2.5");
        var revisedEmbedding = new ModelStructure(embedding.layer(), embedding.children(), attributes);
        var settings = new HashMap<>(root.attributes());
        settings.put("initialization.weights", "ones");
        settings.put("initialization.biases", "constant 0.25");
        var configured = revision.withDefinition(new ModelStructure(root.layer(),
                List.of(revisedEmbedding, root.children().getLast()), settings));

        var reused = configured.build(true).artifact();
        assertEquals(-1, base.state().data("embedding/weight").mismatch(reused.state().data("embedding/weight")));
        Path saved = directory.resolve("initialized.synmodel");
        var reopened = ModelRevision.open(roundTripRebuilt(saved, reused));
        assertEquals("", reopened.importDiagnostic());
        assertEquals("constant 2.5", reopened.definition().children().getFirst().attributes().get("initialization.weights"));
        var state = reopened.build(false).artifact().state();
        assertArrayEquals(new float[] {2.5f, 2.5f, 2.5f, 2.5f, 2.5f, 2.5f},
                state.data("embedding/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
        assertArrayEquals(new float[] {1, 1}, state.data("head/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
        assertArrayEquals(new float[] {.25f}, state.data("head/bias").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
    }

    @Test void explicitWiresAndFrozenSelectionSurviveSaveAndReopen() throws IOException {
        var draft = ModelRevision.create(List.of(INPUT, INPUT), PrecisionPolicy.FLOAT32);
        var head = new ModelStructure(new LayerInfo("head", "Linear", List.of(INPUT), List.of(INPUT), List.of()), List.of(),
                Map.of("input/0", "in:1", "outFeatures", "4"));
        var sum = new ModelStructure(new LayerInfo("sum", "Add", List.of(INPUT, INPUT), List.of(INPUT), List.of()), List.of(),
                Map.of("input/0", "in:0", "input/1", "out:0:head"));
        var root = new ModelStructure(draft.definition().layer(), List.of(head, sum),
                Map.of("precision", "FLOAT32", "output/0", "out:0:sum", "output/1", "out:0:head", "revision/frozen/head/bias", "true"));
        var built = draft.withDefinition(root).build(true);
        assertEquals(List.of("head/weight"), built.model().orElseThrow().trainableParameters());
        Path path = directory.resolve("wired-v22.synmodel");
        var reopened = ModelRevision.open(roundTripLegacy(path, artifact(built.model().orElseThrow())));
        assertEquals("Wired", reopened.definition().layer().kind(), reopened.importDiagnostic());
        assertEquals("in:1", reopened.definition().children().getFirst().attributes().get("input/0"));
        assertEquals(List.of("head/weight"), reopened.build(true).model().orElseThrow().trainableParameters());
        var disconnected = new ModelStructure(head.layer(), List.of(), Map.of("outFeatures", "4"));
        assertThrows(IllegalArgumentException.class,
                () -> draft.withDefinition(new ModelStructure(root.layer(), List.of(disconnected, sum), root.attributes())).build(true));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void zeroSharedRepeatReopensAsAnEditableIdentity(boolean nested) throws IOException {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var body = nested ? block() : Model.define(PrecisionPolicy.FLOAT32, List.of(INPUT, ids), new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(List.of(values.getFirst().neg(), values.getLast())));
        var original = nested ? Model.builder().input(INPUT).repeat("stack", 0, body).build()
                : ControlFlow.repeat("stack", 0, body);
        var path = directory.resolve("zero-repeat.synmodel");
        Artifacts.save(path, ModelPreparation.inference(original, original.initialState()));
        var saved = Artifacts.load(path);
        var revision = ModelRevision.open(saved);
        var root = revision.definition();
        var repeat = nested ? root.children().getFirst() : root;
        var layer = repeat.layer();
        var graph = revision.authoredSource().orElseThrow().graph();
        assertRepeatPorts(repeat, graph, original.inputDescriptors().size());

        var renamed = new LayerInfo("skip", layer.kind(), layer.inputs(), layer.outputs(), layer.stateNames());
        var edited = revision.withUseName(repeat.useId().orElseThrow(), "skip").build(true);
        assertEquals(saved.program().inference(), edited.artifact().program().inference());
        Artifacts.save(path, edited.artifact());
        var reopened = ModelRevision.open(Artifacts.load(path));
        assertEquals("", reopened.importDiagnostic());
        var restored = nested ? reopened.definition().children().getFirst() : reopened.definition();
        assertEquals(renamed, restored.layer());
        assertEquals(repeat.useId(), restored.useId());
        assertEquals(repeat.children(), restored.children());
        var model = reopened.build(true).model().orElseThrow();
        assertTrue(model.schema().entries().isEmpty());
        var inputs = original.inputDescriptors().stream().map(Tensor::input).toList();
        for (ForwardMode mode : ForwardMode.values()) {
            var result = model.forward(inputs, mode);
            assertEquals(inputs.size(), result.outputs().size());
            for (int i = 0; i < inputs.size(); i++) assertSame(inputs.get(i), result.outputs().get(i));
            assertTrue(result.updates().isEmpty());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void projectedZeroRepeatKeepsItsSelectedPortAndNamedSideWhenEdited(boolean scoped) throws IOException {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var tuple = Model.define(PrecisionPolicy.FLOAT32, List.of(INPUT, ids), new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values));
        var builder = Model.builder().input(INPUT).input("other", ids).input("side", ids);
        var model = scoped ? builder.then("use", ControlFlow.repeat("stack", 0, tuple), 1, "side").build()
                : builder.repeat("stack", 0, tuple, 1, "side").build();
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var path = directory.resolve("projected-repeat.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(path));
        var source = revision.authoredSource().orElseThrow();
        var projection = revision.definition().children().getFirst();
        var repeat = projection.children().getFirst();
        var first = repeat.children().getFirst();
        var second = repeat.children().get(1);
        assertEquals("Projection", projection.layer().kind());
        assertEquals(List.of(ids), projection.layer().inputs());
        assertEquals("1", projection.attributes().get("outputIndex"));
        assertEquals(scoped ? "use/stack" : "stack", repeat.layer().name());
        assertRepeatPorts(repeat, source.graph(), 2);
        var operands = new AuthoredPorts(source.graph());
        assertEquals(List.of(second.anchor().orElseThrow().result()), operands.inputs(projection));
        var side = source.graph().inputs().get(source.inputs().get(2).graphInputIndex());
        var other = source.graph().inputs().get(source.inputs().get(1).graphInputIndex());
        assertEquals(List.of(side), operands.inputs(second));
        var firstInlet = new ModelStructure.Anchor(List.of(), operands.inputs(first).getFirst());
        var removal = assertThrows(IllegalArgumentException.class,
                () -> revision.withoutUse(first.useId().orElseThrow(), firstInlet));
        assertTrue(removal.getMessage().contains("Repeat output tuple"), removal::getMessage);
        assertSame(inputs.get(2), revision.build(true).model().orElseThrow().forward(inputs).getFirst());
        var alternate = revision.withOutputSelection(projection.useId().orElseThrow(), 0).build(true);
        assertSame(inputs.getFirst(), alternate.model().orElseThrow().forward(inputs).getFirst());

        var built = revision.withOperand(second.useId().orElseThrow(), 0, new ModelStructure.Anchor(List.of(), other))
                .build(true);
        assertSame(inputs.get(1), built.model().orElseThrow().forward(inputs).getFirst());
        Artifacts.save(path, built.artifact());
        var reopened = ModelRevision.open(Artifacts.load(path));
        var restored = reopened.definition().children().getFirst();
        var restoredRepeat = restored.children().getFirst();
        var restoredPorts = new AuthoredPorts(reopened.authoredSource().orElseThrow().graph());
        assertEquals(operands.inputs(first), restoredPorts.inputs(restoredRepeat.children().getFirst()));
        assertEquals(List.of(other), restoredPorts.inputs(restoredRepeat.children().get(1)));
        assertEquals(second.useId(), restoredRepeat.children().get(1).useId());
        var selection = restored.useId().orElseThrow();
        assertSame(reopened, reopened.withOutputSelection(selection, 1));
        Artifacts.save(path, reopened.withOutputSelection(selection, 0).build(true).artifact());

        var selected = ModelRevision.open(Artifacts.load(path));
        var selectedProjection = selected.definition().children().getFirst();
        assertEquals("0", selectedProjection.attributes().get("outputIndex"));
        assertEquals(restored.useId(), selectedProjection.useId());
        assertEquals(restored.anchor(), selectedProjection.anchor());
        assertEquals(restoredRepeat, selectedProjection.children().getFirst());
        assertEquals(List.of(INPUT), selectedProjection.layer().inputs());
        assertEquals(List.of(INPUT), selectedProjection.layer().outputs());
        assertEquals(List.of(INPUT), selected.definition().layer().outputs());
        var selectedPorts = new AuthoredPorts(selected.authoredSource().orElseThrow().graph());
        assertEquals(List.of(first.anchor().orElseThrow().result()), selectedPorts.inputs(selectedProjection));
        assertSame(inputs.getFirst(), selected.build(true).model().orElseThrow().forward(inputs).getFirst());
    }

    @Test void selectingARepeatPortRejectsOtherUsesBadIndicesAndCyclesWithoutDroppingSharedState() {
        var tuple = Model.define(PrecisionPolicy.FLOAT32, List.of(INPUT, INPUT), new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values));
        var model = Model.builder().input(INPUT).input("side", INPUT).named("kept").linear(4)
                .repeat("stack", 0, tuple, 1, "side").build();
        var saved = ModelPreparation.inference(model, model.initialState());
        var revision = ModelRevision.open(saved);
        var projection = revision.definition().children().getLast();
        var projectionId = projection.useId().orElseThrow();
        var first = projection.children().getFirst().children().getFirst();
        assertThrows(IllegalArgumentException.class, () -> revision.withOutputSelection(first.useId().orElseThrow(), 0));
        assertThrows(IllegalArgumentException.class, () -> revision.withOutputSelection(projectionId, -1));
        assertThrows(IllegalArgumentException.class, () -> revision.withOutputSelection(projectionId, 2));
        var feedback = revision.withOperand(first.useId().orElseThrow(), 0, projection.anchor().orElseThrow());
        var cycle = assertThrows(IllegalArgumentException.class, () -> feedback.withOutputSelection(projectionId, 0));
        assertTrue(cycle.getMessage().contains("cycle"), cycle::getMessage);

        var reselected = revision.withOutputSelection(projectionId, 0).build(true);
        assertEquals(saved.state().schema().entries(), reselected.retained());
        assertTrue(reselected.initialized().isEmpty());
        for (var entry : saved.state().schema().entries())
            assertEquals(-1, saved.state().data(entry.name()).mismatch(reselected.artifact().state().data(entry.name())));
    }

    @Test void aRepeatPortCanRetypeTheTupleWithoutChangingThePublicInputs() {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var tuple = Model.define(PrecisionPolicy.FLOAT32, List.of(INPUT, ids), new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values));
        var model = ControlFlow.repeat("stack", 0, tuple);
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var second = revision.definition().children().get(1);
        var input = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        var retyped = revision.withOperand(second.useId().orElseThrow(), 0, new ModelStructure.Anchor(List.of(), input));
        var replay = retyped.build(true).model().orElseThrow();
        assertEquals(List.of(INPUT, ids), replay.inputDescriptors());
        assertEquals(List.of(INPUT, INPUT), replay.outputDescriptors());
        assertEquals(List.of(INPUT), retyped.definition().children().get(1).layer().inputs());
        var value = Tensor.input(INPUT);
        var actual = replay.forward(List.of(value, Tensor.input(ids)));
        assertSame(value, actual.get(0));
        assertSame(value, actual.get(1));
    }

    private static void assertRepeatPorts(ModelStructure repeat, Graph graph, int outputs) {
        assertEquals("Repeat", repeat.layer().kind());
        assertEquals("0", repeat.attributes().get("count"));
        assertEquals("shared", repeat.attributes().get("sharing"));
        assertTrue(repeat.anchor().isEmpty());
        assertEquals(outputs, repeat.children().size());
        var producers = new AuthoredPorts(graph);
        for (int i = 0; i < outputs; i++) {
            var port = repeat.children().get(i);
            assertEquals("RepeatPort", port.layer().kind());
            assertEquals(repeat.layer().name() + "/output/" + i, port.layer().name());
            assertEquals(Integer.toString(i), port.attributes().get("outputIndex"));
            assertTrue(port.children().isEmpty());
            assertTrue(port.stateUses().isEmpty());
            var producer = producers.producer(port.anchor().orElseThrow().result());
            assertInstanceOf(GraphOperation.Alias.class, producer.operation());
            assertEquals(List.of(repeat.layer().inputs().get(i)), port.layer().inputs());
            assertEquals(List.of(repeat.layer().outputs().get(i)), port.layer().outputs());
        }
    }

    @Test void legacyProjectedZeroRepeatRebuildsFromNamedSideAndOutputIndex() throws IOException {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var inputs = List.of(INPUT, ids, ids);
        var tupleInputs = List.of(INPUT, ids);
        var tuple = Model.define(PrecisionPolicy.FLOAT32, tupleInputs, new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values));
        var model = Model.builder().input(INPUT).input("other", ids).input("side", ids)
                .repeat("stack", 0, tuple, 1, "side").build();
        var repeat = new ModelStructure(new LayerInfo("stack", "Repeat", tupleInputs, tupleInputs, List.of()), List.of(),
                Map.of("count", "0", "sharing", "shared", "input/0", "previous", "input/1", "side"));
        var select = new ModelStructure(new LayerInfo("stack/output", "Select", tupleInputs, List.of(ids), List.of()),
                List.of(), Map.of("index", "1"));
        var projection = new ModelStructure(new LayerInfo("stack", "Projection", tupleInputs, List.of(ids), List.of()),
                List.of(repeat, select), Map.of("outputIndex", "1"));
        var root = new ModelStructure(new LayerInfo("model", "Sequential", inputs, List.of(ids), List.of()), List.of(projection),
                Map.of("inputName/1", "other", "inputName/2", "side"));
        var path = directory.resolve("legacy-projected-repeat.synmodel");
        var legacy = ModelRevision.open(roundTripLegacy(path, artifact(model.withInspection(model.layers(), root))));
        assertTrue(legacy.authoredSource().isEmpty());
        assertEquals("", legacy.importDiagnostic());
        assertEquals("Sequential", legacy.definition().layer().kind());
        var data = inputs.stream().map(Tensor::input).toList();
        assertSame(data.get(2), legacy.build(true).model().orElseThrow().forward(data).getFirst());

        var wiring = new HashMap<>(repeat.attributes());
        wiring.put("input/1", "other");
        var rewired = new ModelStructure(repeat.layer(), repeat.children(), wiring);
        var reconnected = new ModelStructure(projection.layer(), List.of(rewired, select), projection.attributes());
        var changedInput = legacy.withDefinition(new ModelStructure(root.layer(), List.of(reconnected), root.attributes()));
        assertSame(data.get(1), changedInput.build(true).model().orElseThrow().forward(data).getFirst());

        var reselected = new ModelStructure(projection.layer(), List.of(rewired, select), Map.of("outputIndex", "0"));
        var changedOutput = legacy.withDefinition(new ModelStructure(root.layer(), List.of(reselected), root.attributes()));
        assertSame(data.getFirst(), changedOutput.build(true).model().orElseThrow().forward(data).getFirst());

        var promoted = directory.resolve("authored-projected-repeat.synmodel");
        ArtifactMigration.migrate(path, promoted);
        var authored = ModelRevision.open(Artifacts.load(promoted));
        var promotedPort = authored.authoredSource().orElseThrow().structure().children().getFirst();
        assertSame(data.get(2), authored.build(true).model().orElseThrow().forward(data).getFirst());
        Artifacts.save(promoted, authored.withOutputSelection(promotedPort.useId().orElseThrow(), 0).build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(promoted));
        assertSame(data.getFirst(), reopened.build(true).model().orElseThrow().forward(data).getFirst());
    }

    @ParameterizedTest
    @CsvSource({"1, shared", "0, factory", "0, invalid"})
    void repeatWithoutABodyRequiresZeroSharedIterations(String count, String sharing) {
        var model = ControlFlow.repeat("stack", 0, block());
        var authored = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var legacyRoot = new ModelStructure(authored.definition().layer(), List.of(), Map.of("count", "0", "sharing", "shared"));
        var legacy = ModelRevision.open(artifact(model.withInspection(model.layers(), legacyRoot)));
        assertEquals("Repeat", legacy.definition().layer().kind());
        for (var revision : List.of(authored, legacy)) {
            var root = revision.definition();
            var attributes = new HashMap<>(root.attributes());
            attributes.put("count", count);
            attributes.put("sharing", sharing);
            var changed = new ModelStructure(root.layer(), root.children(), attributes);
            assertThrows(IllegalArgumentException.class, () -> revision.withDefinition(changed).build(true));
        }
    }

    @Test void selectingAnotherRepeatOutputRetypesTheActualPublicationOfNestedSequentialGroups() throws IOException {
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(3));
        var repeat = Model.builder().inputExact(INPUT).input("indices", indices)
                .repeat("skip", 0, true, (descriptors, index) -> { throw new AssertionError("zero repeat"); }, 0, "indices").identity().build();
        var nested = Model.builder().inputExact(INPUT).input("indices", indices).then("inner", repeat, "indices").build();
        var model = Model.builder().inputExact(INPUT).input("indices", indices).then("outer", nested, "indices").build();
        var path = directory.resolve("nested-repeat.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(path));
        var outer = revision.definition().children().getFirst();
        var inner = outer.children().getFirst();
        var selector = inner.children().getFirst();
        var repeatPort = selector.children().getFirst().children().getLast();
        var before = revision.authoredSource().orElseThrow();
        var firstFormal = before.graph().inputs().get(before.inputs().getFirst().graphInputIndex());
        var alternative = revision.withOperand(repeatPort.useId().orElseThrow(), 0, new ModelStructure.Anchor(List.of(), firstFormal));
        var reconnected = directory.resolve("nested-repeat-float-side.synmodel");
        Artifacts.save(reconnected, alternative.build(true).artifact());
        var sameOutput = ModelRevision.open(Artifacts.load(reconnected));
        assertEquals(List.of(INPUT), sameOutput.definition().layer().outputs());
        assertEquals(List.of(INPUT, indices), sameOutput.definition().layer().inputs());
        var reconnectedGroup = sameOutput.definition().children().getFirst().children().getFirst();
        assertEquals(inner.layer().inputs(), reconnectedGroup.layer().inputs());
        assertEquals(List.of(INPUT), reconnectedGroup.children().getFirst().children().getFirst()
                .children().getLast().layer().inputs());

        var chosen = revision.withOutputSelection(selector.useId().orElseThrow(), 1);
        Artifacts.save(path, chosen.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(path));
        var revisedOuter = reopened.definition().children().getFirst();
        var revisedInner = revisedOuter.children().getFirst();
        var revisedSelector = revisedInner.children().getFirst();
        var source = reopened.authoredSource().orElseThrow();
        var outputs = source.computation().graph().forwardOutputs();
        assertEquals(List.of(revisedOuter.anchor().orElseThrow().result()), outputs);
        assertEquals(indices, source.graph().value(outputs.getFirst()).descriptor());
        assertEquals(List.of(indices), revisedOuter.layer().outputs());
        assertEquals(List.of(indices), revisedInner.layer().outputs());
        assertEquals(inner.useId(), revisedInner.useId());
        assertEquals(selector.useId(), revisedSelector.useId());
    }

    @Test void reconnectingAUnaryRepeatSeparatesItsPublishedResultFromTheActualScopeInput() throws IOException {
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(3));
        var repeat = Model.builder().inputExact(INPUT)
                .repeat("skip", 0, true, (descriptors, index) -> { throw new AssertionError("zero repeat"); }).build();
        var model = Model.builder().inputExact(INPUT).input("spare", indices).then("nested", repeat).build();
        var path = directory.resolve("unary-repeat.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));

        var revision = ModelRevision.open(Artifacts.load(path));
        var group = revision.definition().children().getFirst();
        var port = group.children().getFirst().children().getFirst();
        var before = revision.authoredSource().orElseThrow();
        var spare = before.graph().inputs().get(before.inputs().getLast().graphInputIndex());
        var reconnect = revision.withOperand(port.useId().orElseThrow(), 0, new ModelStructure.Anchor(List.of(), spare));
        Artifacts.save(path, reconnect.build(true).artifact());

        var reopened = ModelRevision.open(Artifacts.load(path));
        var actual = reopened.definition().children().getFirst();
        var after = reopened.authoredSource().orElseThrow();
        assertEquals(group.useId(), actual.useId());
        assertEquals(List.of(INPUT), actual.layer().inputs());
        assertEquals(List.of(indices), actual.layer().outputs());
        assertEquals(List.of(indices), reopened.definition().layer().outputs());
        assertEquals(List.of(after.graph().inputs().getFirst()), new AuthoredPorts(after.graph()).inputs(actual));
    }

    @Test void changingAnIndependentLaterProjectionDoesNotRetypeEarlierScopeInputs() throws IOException {
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(3));
        var projected = Model.builder().inputExact(INPUT).input("indices", indices)
                .repeat("left-select", 0, true, (descriptors, index) -> { throw new AssertionError("zero repeat"); }, 0, "indices").build();
        var model = Model.builder().inputExact(INPUT).input("indices", indices).then("left", projected, "indices")
                .repeat("right", 0, true, (descriptors, index) -> { throw new AssertionError("zero repeat"); }, 1, "indices").build();
        var path = directory.resolve("independent-projections.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));

        var revision = ModelRevision.open(Artifacts.load(path));
        var left = revision.definition().children().getFirst();
        var right = revision.definition().children().getLast();
        var selected = revision.withOutputSelection(right.useId().orElseThrow(), 0);
        Artifacts.save(path, selected.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(path));
        var earlier = reopened.definition().children().getFirst();
        var after = reopened.authoredSource().orElseThrow();
        assertEquals(left.useId(), earlier.useId());
        assertEquals(left.layer(), earlier.layer());
        assertEquals(List.of(INPUT), reopened.definition().layer().outputs());
        var ports = new AuthoredPorts(after.graph());
        assertEquals(after.inputs().stream().map(port -> after.graph().inputs().get(port.graphInputIndex())).toList(),
                ports.inputs(earlier));
    }

    @Test void rejectsChangingAnUnprovenInputOfAnEmptySequentialAfterSelectingARepeatOutput() throws IOException {
        var passthrough = Model.builder().inputExact(INPUT).named("hop").identity().build();
        var identity = ModelRevision.open(ModelPreparation.inference(passthrough, passthrough.initialState()));
        var source = identity.authoredSource().orElseThrow();
        var formal = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        var empty = identity.withoutUse(source.structure().children().getFirst().useId().orElseThrow(),
                new ModelStructure.Anchor(List.of(), formal)).build(true).model().orElseThrow();
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(3));
        var model = Model.builder().inputExact(INPUT).input("indices", indices)
                .repeat("skip", 0, true, (inputs, index) -> { throw new AssertionError("zero repeat"); }, 0, "indices")
                .then("passthrough", empty).build();
        var path = directory.resolve("repeat-empty-group.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));

        var revision = ModelRevision.open(Artifacts.load(path));
        var selector = revision.definition().children().getFirst().useId().orElseThrow();
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withOutputSelection(selector, 1));
        assertTrue(failure.getMessage().contains("passthrough"), failure::getMessage);
    }

    @Test void projectedRepeatInAWiredModelUsesTheFinalTuple() {
        var draft = ModelRevision.create(List.of(INPUT, INPUT), PrecisionPolicy.FLOAT32);
        var boundary = draft.definition().layer();
        var swap = draft.withDefinition(new ModelStructure(boundary, List.of(),
                Map.of("output/0", "in:1", "output/1", "in:0"))).build(false).model().orElseThrow();
        var model = Model.builder().input(INPUT).input("side", INPUT).repeat("r", 2, swap, 1, "side").build();
        var projection = model.structure().children().getFirst();
        var connections = new HashMap<>(projection.attributes());
        connections.put("input/0", "in:1");
        connections.put("input/1", "in:0");
        var step = new ModelStructure(projection.layer(), projection.children(), connections);
        var wired = draft.withDefinition(new ModelStructure(
                new LayerInfo("model", "Wired", boundary.inputs(), List.of(INPUT), List.of()),
                List.of(step), Map.of("output/0", "out:0:r"))).build(false);
        var revision = ModelRevision.open(wired.artifact());
        assertEquals("", revision.importDiagnostic());
        var inputs = List.of(Tensor.input(INPUT), Tensor.input(INPUT));
        assertSame(inputs.getFirst(), revision.build(true).model().orElseThrow().forward(inputs).getFirst());
    }

    @Test void repeatKeepsExistingIndependentOrSharedStateWhenItGrows() {
        for (boolean shared : List.of(true, false)) {
            var base = artifact(shared ? ControlFlow.repeat("stack", 2, block()) : ControlFlow.repeat("stack", 2, index -> block()));
            var revision = ModelRevision.open(base);
            var root = revision.definition();
            assertEquals("Repeat", root.layer().kind(), revision.importDiagnostic());
            var options = new HashMap<>(root.attributes());
            options.put("count", "3");
            var edit = revision.withDefinition(new ModelStructure(root.layer(), root.children(), options)).build(true);
            assertEquals(shared ? 2 : 4, edit.retained().size());
            assertEquals(shared ? 0 : 2, edit.initialized().size());
            assertEquals("3", edit.artifact().program().structure().orElseThrow().attributes().get("count"));
            assertEquals("", ModelRevision.open(edit.artifact()).importDiagnostic());
        }
    }

    @Test void opaqueDefinitionUsesStoredInferenceAndNeedsExplicitTrainingBehavior() {
        var original = artifact(Model.builder().input(INPUT).linear(4).then(Tensor::tanh).build());
        var description = new ModelMetadata("opaque", "", "", "", 0, "", Map.of(), "", Map.of());
        var base = new ModelArtifact(original.program().withMetadata(description), original.state());
        var opened = ModelRevision.open(base);
        assertEquals("Captured", opened.definition().layer().kind());
        assertThrows(IllegalArgumentException.class, () -> opened.build(false));
        var captured = opened.build(true);
        assertEquals(base.program().inference(), captured.artifact().program().inference());
        assertEquals(Optional.of(description), captured.artifact().program().metadata());
        assertTrue(captured.model().isEmpty());
        var changed = new HashMap<>(opened.definition().attributes());
        changed.put("output/0", "value:0");
        var identity = opened.withDefinition(new ModelStructure(opened.definition().layer(), List.of(), changed)).build(true);
        assertEquals(identity.artifact().program().inference().graph().graph().inputs().getFirst(),
                identity.artifact().program().inference().graph().forwardOutputs().getFirst());
        assertThrows(IllegalStateException.class, () -> captured.prepareTraining(0, INPUT,
                (prediction, target) -> prediction.meanSquaredError(target, LossReduction.NONE),
                new AdamW(.001, .9, .999, 1e-8, .01)));
    }

    @Test void importedPredictionMatchDoesNotAuthorizeTraining() {
        var standard = block();
        var custom = Model.define(standard.precision(), standard.inputDescriptors(), standard.schema(),
                standard.stateInputs(), standard.initializations(), (inputs, state, mode) -> {
                    var result = standard.forward(inputs, state, mode);
                    return mode == ForwardMode.TRAINING
                            ? new ForwardResult(List.of(result.outputs().getFirst().neg()), result.updates()) : result;
                }).withInspection(standard.layers(), standard.structure());
        var revision = ModelRevision.open(artifact(custom));
        assertEquals("", revision.importDiagnostic());
        var built = revision.withDefinition(revision.definition()).build(true);
        var optimizer = new AdamW(.001, .9, .999, 1e-8, .01);
        assertThrows(IllegalStateException.class, () -> built.prepareTraining(0, INPUT,
                (prediction, target) -> prediction.meanSquaredError(target, LossReduction.NONE), optimizer));
        assertTrue(built.prepareTraining(0, INPUT,
                (prediction, target) -> prediction.meanSquaredError(target, LossReduction.NONE), optimizer, true)
                .program().training().isPresent());
    }

    @Test void repeatUsesTheEditedUpstreamWidth() {
        for (boolean shared : List.of(true, false)) {
            var relu = Model.builder().input(INPUT).relu().build();
            var builder = Model.builder().input(INPUT).named("projection").linear(4);
            if (shared) builder.repeat("stack", 2, relu);
            else builder.repeat("stack", 2, index -> Model.builder().input(INPUT).relu().build());
            var revision = ModelRevision.open(artifact(builder.build()));
            assertEquals("", revision.importDiagnostic());
            var root = revision.definition();
            var projection = root.children().getFirst();
            var options = new HashMap<>(projection.attributes());
            options.put("outFeatures", "6");
            var edited = new ModelStructure(root.layer(),
                    List.of(new ModelStructure(projection.layer(), projection.children(), options), root.children().getLast()),
                    root.attributes());
            var built = revision.withDefinition(edited).build(true);
            assertEquals(Shape.of(2, 6), built.model().orElseThrow().outputDescriptor().shape());
            assertEquals("", ModelRevision.open(built.artifact()).importDiagnostic());
        }
    }

    private static Model block() { return Model.builder().input(INPUT).named("projection").linear(4).build(); }

    private static ModelArtifact roundTripLegacy(Path path, ModelArtifact artifact) throws IOException {
        LegacyV22Fixture.save(path, artifact);
        return ArtifactMigration.load(path);
    }

    private static ModelArtifact roundTripRebuilt(Path path, ModelArtifact artifact) throws IOException {
        // Some historical reconstructions are still Java-only. Exercise their on-disk inspection
        // through V22 instead of treating a standalone hierarchy as a native V23 definition.
        if (artifact.program().structure().isPresent()) return roundTripLegacy(path, artifact);
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }

    private static ModelArtifact artifact(Model model) {
        var data = model.inputDescriptors().stream().map(Tensor::input).toList();
        var inputs = new ArrayList<>(data);
        model.schema().entries().forEach(entry -> inputs.add(model.stateInputs().get(entry.name())));
        var graph = StateCapture.capture(CaptureRequest.forward(model.forward(data)).withInputs(inputs),
                model.schema(), model.stateInputs(), Map.of());
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(), Optional.empty(), Optional.of(model.structure())),
                model.initialState());
    }
}
