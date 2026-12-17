package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredLinearHeadRevisionTest {
    private static final TensorDescriptor INPUT = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
    private static final long ORIGINAL_SEED = 23;
    private static final long HEAD_SEED = 71;
    private static final Set<String> ENCODER = Set.of("encoder/weight", "encoder/bias");
    private static final Set<String> HEAD = Set.of("head/weight", "head/bias");

    @TempDir Path directory;

    @Test void replacesAHeadEvenWhenItsNameAndWidthMatchAcrossFiles() throws IOException {
        var model = classifier("head", ORIGINAL_SEED);
        var modelValues = noninitialValues(model);
        var objective = new ModelPreparation.Objective(0, model.outputDescriptor(), (prediction, target) -> {
            var error = prediction.sub(target);
            return error.mul(error).mean();
        }, Map.of());
        var evaluation = new ModelPreparation.Evaluation(0, model.outputDescriptor(),
                Map.of("error", (prediction, target) -> MetricValue.mean(prediction.sub(target).abs())));
        var saved = roundTrip("original", ModelPreparation.training(model, modelValues, objective,
                Optional.of(evaluation), new Sgd(.03125), false, Optional.empty()));
        assertTrue(saved.program().training().isPresent());
        assertTrue(saved.program().evaluation().isPresent());
        assertValues(modelValues, saved.state(), ENCODER);
        assertValues(modelValues, saved.state(), HEAD);

        var original = ModelRevision.open(saved);
        var oldHead = use(original, "head");
        var oldUse = oldHead.useId().orElseThrow();
        var built = original.withLinearHead(oldUse, 3, HEAD_SEED).build(true);
        assertEquals(ENCODER, names(built.retained()));
        assertEquals(HEAD, names(built.initialized()));
        var replaced = roundTrip("replaced", built.artifact());
        assertTrue(replaced.program().training().isEmpty());
        assertTrue(replaced.program().evaluation().isEmpty());
        assertEquals(saved.program().outputTypes(), replaced.program().outputTypes());
        assertEquals(modelValues.schema(), replaced.state().schema());
        assertValues(modelValues, replaced.state(), ENCODER);
        var expectedHead = classifier("head", HEAD_SEED).initialState();
        assertValues(expectedHead, replaced.state(), HEAD);
        for (String slot : HEAD) {
            assertNotEquals(-1L, saved.state().data(slot).mismatch(replaced.state().data(slot)), slot);
            assertNotEquals(owner(saved, slot), owner(replaced, slot), slot);
        }
        assertEquals(owner(replaced, "head/weight"), owner(replaced, "head/bias"));
        for (String slot : ENCODER) assertEquals(owner(saved, slot), owner(replaced, slot), slot);
        var reopened = ModelRevision.open(replaced);
        var newHead = use(reopened, "head");
        assertNotEquals(oldUse, newHead.useId().orElseThrow());
        assertEquals(oldHead.stateUses(), newHead.stateUses());
        assertEquals(use(original, "encoder").useId(), use(reopened, "encoder").useId());

        // Both components must use their persisted recipes, not the snapshot presented at open time.
        var differentSnapshot = roundTrip("replaced-with-supplied-values", new ModelArtifact(replaced.program(), modelValues));
        var fresh = ModelRevision.open(differentSnapshot).build(false);
        assertTrue(fresh.retained().isEmpty());
        assertEquals(Set.of("encoder/weight", "encoder/bias", "head/weight", "head/bias"), names(fresh.initialized()));
        assertValues(model.initialState(), fresh.artifact().state(), ENCODER);
        assertValues(expectedHead, fresh.artifact().state(), HEAD);
    }

    @Test void renamingSelectsByUseAndKeepsCanonicalPathsDespiteAnEqualShapedEncoder() throws IOException {
        var model = classifier("head", ORIGINAL_SEED);
        var values = noninitialValues(model);
        var saved = roundTrip("before-rename", ModelPreparation.inference(model, values));
        var original = ModelRevision.open(saved);
        var oldHead = use(original, "head");
        var id = oldHead.useId().orElseThrow();
        var built = original.withUseName(id, "classifier").build(true);
        assertEquals(names(values.schema().entries()), names(built.retained()));
        assertTrue(built.initialized().isEmpty());
        var renamed = roundTrip("renamed", built.artifact());
        var reopened = ModelRevision.open(renamed);
        var head = use(reopened, "classifier");
        assertEquals(id, head.useId().orElseThrow());
        assertEquals(oldHead.stateUses(), head.stateUses());
        assertEquals(values.schema(), renamed.state().schema());
        assertEquals(saved.program().inference(), renamed.program().inference());
        assertEquals(use(original, "encoder"), use(reopened, "encoder"));
        for (String slot : HEAD) assertEquals(owner(saved, slot), owner(renamed, slot), slot);
        assertValues(values, renamed.state(), HEAD);
        assertValues(values, renamed.state(), ENCODER);

        // A replacement derives its seed from the current display name, not the old canonical path.
        var replacement = reopened.withLinearHead(id, 3, HEAD_SEED).build(true).artifact();
        var seeded = classifier("classifier", HEAD_SEED).initialState();
        assertEquals(values.schema(), replacement.state().schema());
        for (String role : List.of("weight", "bias")) {
            assertEquals(-1L, seeded.data("classifier/" + role).mismatch(replacement.state().data("head/" + role)), role);
        }
    }

    @Test void changesWidthOfABiasFreeMixedPrecisionHead() throws IOException {
        var precision = PrecisionPolicy.MIXED_BFLOAT16;
        var model = Model.builder().input(INPUT).precision(precision).named("head").linear(3, false).build();
        var saved = roundTrip("bias-free", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var id = use(revision, "head").useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> revision.withLinearHead(id, 0, HEAD_SEED).build(true));

        var built = revision.withLinearHead(id, 5, HEAD_SEED).build(true);
        assertTrue(built.retained().isEmpty());
        assertEquals(Set.of("head/weight"), names(built.initialized()));
        var replaced = roundTrip("wider", built.artifact());
        var expected = Model.builder().input(INPUT).precision(precision).seed(HEAD_SEED)
                .named("head").linear(5, false).build();
        assertEquals(expected.schema(), replaced.state().schema());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(5, 3)),
                replaced.state().schema().entry("head/weight").descriptor());
        assertEquals(expected.outputDescriptor(), ModelRevision.open(replaced).build(true).model().orElseThrow().outputDescriptor());
        assertValues(expected.initialState(), replaced.state(), Set.of("head/weight"));
    }

    @Test void resizingDoesNotRetypeAnUnanchoredPrefixWithTheOldOutputShape() throws IOException {
        var model = Model.builder().input(INPUT).named("prefix").relu().named("head").linear(3).build();
        var saved = roundTrip("with-prefix", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var prefix = use(revision, "prefix");
        var id = use(revision, "head").useId().orElseThrow();
        var derived = roundTrip("with-wider-head", revision.withLinearHead(id, 5, HEAD_SEED).build(true).artifact());
        var reopened = ModelRevision.open(derived);
        assertEquals(prefix, use(reopened, "prefix"));
        assertEquals(List.of(INPUT), use(reopened, "head").layer().inputs());
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5)))),
                derived.program().outputTypes());
    }

    @Test void resizingReachesBothEnclosingSequentialOutputs() throws IOException {
        var child = Model.builder().inputExact(INPUT).relu().named("head").linear(3).build();
        var nested = Model.builder().inputExact(INPUT).then("inner", child).build();
        var model = Model.builder().inputExact(INPUT).then("outer", nested).build();
        var saved = roundTrip("nested-head", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var inner = use(revision, "outer/model").children().getFirst();
        var id = inner.children().getLast().useId().orElseThrow();
        var derived = roundTrip("nested-wider-head", revision.withLinearHead(id, 5, HEAD_SEED).build(true).artifact());
        var reopened = ModelRevision.open(derived);
        var outer = use(reopened, "outer/model");
        var resized = List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5)));
        assertEquals(resized, outer.layer().outputs());
        assertEquals(resized, outer.children().getFirst().layer().outputs());
        assertEquals(List.of(new ValueType.Tensor(resized.getFirst())), derived.program().outputTypes());
    }

    @Test void rejectsReplacingTheOwnerOfASharedWeightWithoutTakingItsSlot() throws IOException {
        var weight = Tensor.input(DataType.FLOAT32, Shape.of(3, 3));
        var model = Model.builder().input(INPUT).named("first").linear(weight).named("second").linear(weight).build();
        var slot = "first/weight";
        var state = model.initialState(Map.of(slot, floats(1, 2, 3, 4, 5, 6, 7, 8, 9)));
        var saved = roundTrip("shared", ModelPreparation.inference(model, state));
        var revision = ModelRevision.open(saved);
        var first = use(revision, "first");
        var second = use(revision, "second");
        assertEquals(List.of(new ModelStructure.StateUse("weight", slot)), first.stateUses());
        assertEquals(first.stateUses(), second.stateUses());

        var error = assertThrows(IllegalArgumentException.class,
                () -> revision.withLinearHead(second.useId().orElseThrow(), 3, HEAD_SEED).build(true));
        assertTrue(error.getMessage().toLowerCase(Locale.ROOT).contains("shared"), error::getMessage);
        var unchanged = revision.build(true).artifact();
        assertEquals(saved.program().source(), unchanged.program().source());
        assertEquals(owner(saved, slot), owner(unchanged, slot));
        assertValues(state, unchanged.state(), Set.of(slot));
    }

    @Test void aGenuinelySuppliedWeightStillRequiresItsSnapshot() throws IOException {
        var weight = Tensor.input(DataType.FLOAT32, Shape.of(3, 3));
        var model = Model.builder().input(INPUT).named("supplied").linear(weight).build();
        var slot = "supplied/weight";
        var values = model.initialState(Map.of(slot, floats(1, 2, 3, 4, 5, 6, 7, 8, 9)));
        var saved = roundTrip("supplied", ModelPreparation.inference(model, values));
        var revision = ModelRevision.open(saved);
        assertValues(values, revision.build(true).artifact().state(), Set.of(slot));
        var error = assertThrows(IllegalArgumentException.class, () -> revision.build(false));
        var diagnostic = error.getMessage();
        assertTrue(diagnostic.contains(slot) && diagnostic.toLowerCase(Locale.ROOT).contains("initializ"), diagnostic);
    }

    @Test void restoresRecipesForAFlattenedSingleLinearBranchFromDisk() throws IOException {
        var model = Model.builder().inputExact(INPUT).seed(ORIGINAL_SEED).fork("features")
                .branch("left", b -> b.linear(3)).branch("right", b -> b.identity()).concat(-1).build();
        var supplied = Map.of("features/left/layers/0/bias", floats(1, 2, 3),
                "features/left/layers/0/weight", floats(1, 2, 3, 4, 5, 6, 7, 8, 9));
        var values = model.initialState(supplied);
        var original = model.initialState();
        for (String name : supplied.keySet()) assertNotEquals(-1L, original.data(name).mismatch(values.data(name)), name);
        var saved = roundTrip("branch", ModelPreparation.inference(model, values));
        var fresh = ModelRevision.open(saved).build(false);
        assertEquals(supplied.keySet(), names(fresh.initialized()));
        assertValues(original, fresh.artifact().state(), supplied.keySet());
    }

    @Test void overridingOneRecipeDoesNotPresentADefaultForThatSlot() throws IOException {
        var model = Model.builder().input(INPUT).named("head").linear(3).build()
                .withInitialization("head/bias", Initializers.ones(), 0);
        var saved = roundTrip("overridden-bias", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        assertValues(model.initialState(), revision.build(true).artifact().state(), Set.of("head/bias", "head/weight"));
        var error = assertThrows(IllegalArgumentException.class, () -> revision.build(false));
        assertTrue(error.getMessage().contains("head/bias"), error::getMessage);
    }

    private static Model classifier(String head, long seed) {
        return Model.builder().input(INPUT).seed(seed).named("encoder").linear(3).gelu().named(head).linear(3).build();
    }

    private static StateSnapshot noninitialValues(Model model) {
        var state = model.initialState(Map.of(
                "encoder/weight", floats(1, 2, 3, 4, 5, 6, 7, 8, 9), "encoder/bias", floats(1, 2, 3),
                "head/weight", floats(-1, -2, -3, -4, -5, -6, -7, -8, -9), "head/bias", floats(-1, -2, -3)));
        var initial = model.initialState();
        for (var entry : state.schema().entries()) {
            var slot = entry.name();
            assertNotEquals(-1L, initial.data(slot).mismatch(state.data(slot)), slot);
        }
        return state;
    }

    private ModelArtifact roundTrip(String name, ModelArtifact artifact) throws IOException {
        var file = directory.resolve(name + ".synmodel");
        Artifacts.save(file, artifact);
        return Artifacts.load(file);
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return revision.definition().children().stream().filter(child -> child.layer().name().equals(name))
                .findFirst().orElseThrow();
    }

    private static UUID owner(ModelArtifact artifact, String slot) {
        return artifact.program().source().orElseThrow().stateSlots().get(slot).ownerId();
    }

    private static Set<String> names(List<StateEntry> entries) {
        return entries.stream().map(StateEntry::name).collect(Collectors.toSet());
    }

    private static void assertValues(StateSnapshot expected, StateSnapshot actual, Set<String> slots) {
        for (String slot : slots) assertEquals(-1L, expected.data(slot).mismatch(actual.data(slot)), slot);
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(Float.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
}
