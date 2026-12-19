package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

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

    @Test void resizesAnEncoderThroughPersistedGeluAndGatherWithoutReplacingEitherLinear() throws IOException {
        var model = wideClassifier(64);
        var originalState = model.initialState();
        String encoderWeight = "backbone/encoder/weight";
        String encoderBias = "backbone/encoder/bias";
        String headWeight = "classifier/head/weight";
        String headBias = "classifier/head/bias";
        var initialized = Set.of(encoderWeight, encoderBias, headWeight);
        var learned = model.initialState(Map.of(
                encoderWeight, filled(64 * 128, 1), encoderBias, filled(64, 2),
                headWeight, filled(10 * 64, 3), headBias, filled(10, 4)));
        var saved = roundTrip("width-before", ModelPreparation.inference(model, learned));
        var original = ModelRevision.open(saved);
        var encoder = use(original, "backbone/encoder");
        var head = use(original, "classifier/head");
        var renamed = original.withUseName(encoder.useId().orElseThrow(), "projection")
                .withUseName(head.useId().orElseThrow(), "encoder");
        var edit = renamed.withLinearWidth(encoder.useId().orElseThrow(), 96).build(true);
        assertEquals(Set.of(headBias), names(edit.retained()));
        assertEquals(initialized, names(edit.initialized()));

        var resized = roundTrip("width-after", edit.artifact());
        var reopened = ModelRevision.open(resized);
        var expected = wideClassifier(96);
        assertEquals(expected.schema(), resized.state().schema());
        assertEquals(expected.outputDescriptor(), reopened.build(true).model().orElseThrow().outputDescriptor());
        assertValues(expected.initialState(), resized.state(), initialized);
        assertValues(learned, resized.state(), Set.of(headBias));
        assertValues(originalState, reopened.build(false).artifact().state(), Set.of(headBias));
        for (var entry : saved.state().schema().entries())
            assertEquals(owner(saved, entry.name()), owner(resized, entry.name()), entry.name());

        var priorSource = saved.program().source().orElseThrow();
        var nextSource = resized.program().source().orElseThrow();
        assertEquals(priorSource.inputs(), nextSource.inputs());
        assertEquals(priorSource.computation().graph().forwardOutputs(), nextSource.computation().graph().forwardOutputs());
        var originalUses = List.of(encoder, use(original, "gelu"), use(original, "selection"), head);
        var revisedUses = List.of(use(reopened, "projection"), use(reopened, "gelu"),
                use(reopened, "selection"), use(reopened, "encoder"));
        var priorPorts = new AuthoredPorts(priorSource.graph());
        var nextPorts = new AuthoredPorts(nextSource.graph());
        for (int i = 0; i < originalUses.size(); i++) {
            var prior = originalUses.get(i);
            var revised = revisedUses.get(i);
            assertEquals(prior.useId(), revised.useId());
            assertEquals(prior.stateUses(), revised.stateUses());
            assertEquals(prior.anchor(), revised.anchor());
            assertEquals(priorPorts.inputs(prior), nextPorts.inputs(revised));
        }
        assertEquals(expected.structure().children().stream().map(step -> step.layer().inputs()).toList(),
                revisedUses.stream().map(step -> step.layer().inputs()).toList());
        assertEquals(expected.structure().children().stream().map(step -> step.layer().outputs()).toList(),
                revisedUses.stream().map(step -> step.layer().outputs()).toList());
    }

    @Test void retainingAnOwnedRoleKeepsItsOriginalColdRecipe() throws IOException {
        var model = classifier("head", ORIGINAL_SEED);
        var learned = noninitialValues(model);
        var saved = roundTrip("owned-weight-before", ModelPreparation.inference(model, learned));
        var original = ModelRevision.open(saved);
        var id = use(original, "head").useId().orElseThrow();
        var kept = original.withLinearHead(id, 3, HEAD_SEED, Set.of("weight")).build(true);
        assertEquals(Set.of("encoder/weight", "encoder/bias", "head/weight"), names(kept.retained()));
        assertEquals(Set.of("head/bias"), names(kept.initialized()));
        var revised = roundTrip("owned-weight-after", kept.artifact());
        assertNotEquals(id, use(ModelRevision.open(revised), "head").useId().orElseThrow());
        assertEquals(owner(saved, "head/weight"), owner(revised, "head/weight"));
        assertNotEquals(owner(saved, "head/bias"), owner(revised, "head/bias"));
        assertValues(learned, revised.state(), Set.of("head/weight"));
        assertValues(model.initialState(), ModelRevision.open(revised).build(false).artifact().state(), Set.of("head/weight"));
        assertThrows(IllegalArgumentException.class, () -> original.withLinearHead(id, 4, HEAD_SEED, Set.of("weight")));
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

    @Test void sameIdentityResizeDoesNotRetypeAnUnanchoredPrefixWithTheOldOutputShape() throws IOException {
        var model = Model.builder().input(INPUT).named("prefix").relu().named("head").linear(3).build();
        var original = ModelRevision.open(roundTrip("width-with-prefix", ModelPreparation.inference(model, model.initialState())));
        var head = use(original, "head");
        var edited = original.withLinearWidth(head.useId().orElseThrow(), 5).build(true);
        var reopened = ModelRevision.open(roundTrip("width-with-prefix-wider", edited.artifact()));
        assertEquals(use(original, "prefix"), use(reopened, "prefix"));
        assertEquals(head.useId(), use(reopened, "head").useId());
        assertEquals(List.of(INPUT), use(reopened, "head").layer().inputs());
        assertEquals(List.of(INPUT.withShape(Shape.of(2, 5))), reopened.definition().layer().outputs());
    }

    @Test void sameIdentityResizeRejectsAnAffectedOpaqueBoundaryEvenIfItsOutputIsUnchanged() {
        var model = Model.builder().input(INPUT).named("head").linear(3).named("reducer")
                .then(value -> value.sum()).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var id = use(original, "head").useId().orElseThrow();
        var failure = assertThrows(IllegalArgumentException.class, () -> original.withLinearWidth(id, 5));
        assertTrue(failure.getMessage().contains("reducer"), failure::getMessage);
    }

    @Test void sameIdentityResizeRejectsAnOpaqueCallbackThatCapturedItsInputWidth() throws IOException {
        var model = Model.builder().input(INPUT).named("head").linear(3).named("input-width")
                .then(value -> Tensor.scalar(ScalarValue.int64(
                        value.descriptor().shape().dimension(1).staticSize().orElseThrow())))
                .build();
        var saved = roundTrip("captured-width", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var head = use(revision, "head").useId().orElseThrow();
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withLinearWidth(head, 5));
        assertTrue(failure.getMessage().contains("input-width"), failure::getMessage);
    }

    @Test void sameIdentityResizeRejectsAnOpaqueChildThatHasAnExplicitInputPort() throws IOException {
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(INPUT), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(Tensor.scalar(ScalarValue.int64(
                        data.getFirst().descriptor().shape().dimension(1).staticSize().orElseThrow()))));
        var model = Model.builder().input(INPUT).named("head").linear(3).then("explicit-width", child).build();
        var saved = roundTrip("explicit-captured-width", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var head = use(revision, "head").useId().orElseThrow();
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withLinearWidth(head, 5));
        assertTrue(failure.getMessage().contains("explicit-width"), failure::getMessage);
    }

    @Test void sameIdentityResizeRejectsAnAffectedUnanchoredUseAfterItsConsumerIsRewired() {
        var model = Model.builder().input(INPUT.withShape(Shape.of(2, 1, 3)))
                .named("head").linear(3).named("unanchored").maxPool1d(1)
                .named("output").identity().build();
        var original = ModelRevision.open(AuthoredModelEditTest.historicalUnanchored(model, "unanchored"));
        var source = original.authoredSource().orElseThrow();
        var input = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        var output = use(original, "output").useId().orElseThrow();
        var detached = original.withOperand(output, 0, new ModelStructure.Anchor(List.of(), input));
        var head = use(detached, "head").useId().orElseThrow();
        var failure = assertThrows(IllegalArgumentException.class, () -> detached.withLinearWidth(head, 5));
        assertTrue(failure.getMessage().contains("unanchored"), failure::getMessage);
    }

    @Test void sameIdentityResizeDoesNotBroadcastAnEarlyAddOrMultiplyBranch() {
        for (boolean add : List.of(true, false)) {
            var fork = Model.builder().input(INPUT).fork("split").branch("left", b -> b.linear(3))
                    .branch("middle", b -> b.identity()).branch("right", b -> b.identity());
            var model = (add ? fork.add() : fork.multiply()).build();
            var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
            var split = original.definition().children().getFirst();
            var id = split.children().getFirst().useId().orElseThrow();
            var failure = assertThrows(IllegalArgumentException.class, () -> original.withLinearWidth(id, 1));
            assertTrue(failure.getMessage().contains("exactly equal"), failure::getMessage);
        }
    }

    @Test void sameIdentityResizeRetypesBothIdentityBranchesAndTheirStack() throws IOException {
        var model = Model.builder().input(INPUT).named("head").linear(3).fork("split")
                .branch("left", b -> b.identity()).branch("right", b -> b.identity()).stack(0).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var head = use(original, "head").useId().orElseThrow();
        var revised = original.withLinearWidth(head, 5).build(true);
        var reopened = ModelRevision.open(roundTrip("width-with-stack", revised.artifact()));
        var split = reopened.definition().children().getLast();
        var merge = split.children().getLast();
        var branchShape = INPUT.withShape(Shape.of(2, 5));
        var stackShape = INPUT.withShape(Shape.of(2, 2, 5));

        assertEquals(List.of(branchShape), split.layer().inputs());
        for (var branch : split.children().subList(0, 2)) {
            assertEquals(List.of(branchShape), branch.layer().inputs());
            assertEquals(List.of(branchShape), branch.layer().outputs());
        }
        assertEquals(List.of(branchShape, branchShape), merge.layer().inputs());
        assertEquals(List.of(stackShape), merge.layer().outputs());
        assertEquals(List.of(stackShape), split.layer().outputs());
        assertEquals(List.of(stackShape), reopened.definition().layer().outputs());
    }

    @ParameterizedTest
    @CsvSource({"false, 0", "false, 1", "true, 0", "true, 1"})
    void sameIdentityResizeRetypesAReopenedRepeatTuple(boolean scoped, int selected) throws IOException {
        var originalWidth = INPUT.withShape(Shape.of(2, 4));
        var wider = INPUT.withShape(Shape.of(2, 5));
        var side = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var tuple = Model.define(PrecisionPolicy.FLOAT32, List.of(originalWidth, side), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(data));
        var builder = Model.builder().inputExact(INPUT).input("side", side).named("encoder").linear(4);
        var model = scoped
                ? builder.then("nested", Model.builder().inputExact(originalWidth).input("side", side)
                        .repeat("repeat", 0, tuple, selected, "side").build(), "side").build()
                : builder.repeat("repeat", 0, tuple, selected, "side").build();

        var saved = roundTrip("width-repeat-before", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var encoder = use(revision, "encoder").useId().orElseThrow();
        var built = revision.withLinearWidth(encoder, 5).build(true);
        var reopened = ModelRevision.open(roundTrip("width-repeat-after", built.artifact()));
        var graph = reopened.authoredSource().orElseThrow().graph();
        var ports = new AuthoredPorts(graph);
        var expectedTuple = List.of(wider, side);
        var expectedOutput = List.of(expectedTuple.get(selected));

        var projection = reopened.definition().children().getLast();
        if (scoped) {
            assertEquals(expectedTuple, projection.layer().inputs());
            assertEquals(expectedOutput, projection.layer().outputs());
            assertEquals(expectedTuple, ports.inputs(projection).stream().map(input -> graph.value(input).descriptor()).toList());
            projection = projection.children().getFirst();
        }
        var repeat = projection.children().getFirst();
        assertEquals(expectedTuple, repeat.layer().inputs());
        assertEquals(expectedTuple, repeat.layer().outputs());
        assertEquals(expectedOutput, projection.layer().inputs());
        assertEquals(expectedOutput, reopened.definition().layer().outputs());
        assertEquals(List.of(repeat.children().get(selected).anchor().orElseThrow().result()), ports.inputs(projection));
        for (int i = 0; i < expectedTuple.size(); i++) {
            var port = repeat.children().get(i);
            assertEquals(List.of(expectedTuple.get(i)), port.layer().inputs());
            assertEquals(List.of(expectedTuple.get(i)), port.layer().outputs());
        }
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

    @Test void replacesAHeadPublishedThroughNestedRepeatScopesButNotThroughAnIdentity() throws IOException {
        var tuple = Model.define(PrecisionPolicy.FLOAT32, List.of(INPUT, INPUT), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(data));
        var child = Model.builder().inputExact(INPUT).input("side", INPUT)
                .repeat("repeat", 0, tuple, 1, "side").named("head").linear(3).build();
        var nested = Model.builder().inputExact(INPUT).input("side", INPUT).then("inner", child, "side").build();
        var model = Model.builder().inputExact(INPUT).input("side", INPUT).then("outer", nested, "side").build();
        var saved = roundTrip("nested-repeat-head", ModelPreparation.inference(model, model.initialState())
                .withRunSection(new RunSection(new byte[] {1, 7, 3})));
        var revision = ModelRevision.open(saved);
        var outer = use(revision, "outer/model");
        var inner = outer.children().getFirst();
        var head = inner.children().stream().filter(childUse -> childUse.layer().kind().equals("Linear"))
                .findFirst().orElseThrow();
        var originalId = head.useId().orElseThrow();
        var source = revision.authoredSource().orElseThrow();
        var ports = new AuthoredPorts(source.graph());
        var innerResult = inner.anchor().orElseThrow().result();
        var outerResult = outer.anchor().orElseThrow().result();
        assertInstanceOf(GraphOperation.Alias.class, ports.producer(innerResult).operation());
        assertInstanceOf(GraphOperation.Alias.class, ports.producer(outerResult).operation());
        assertEquals(List.of(head.anchor().orElseThrow().result()), ports.producer(innerResult).inputs());
        assertEquals(List.of(innerResult), ports.producer(outerResult).inputs());
        assertEquals(List.of(outerResult), source.computation().graph().forwardOutputs());
        assertTrue(saved.runSection().isPresent());

        var derived = roundTrip("nested-repeat-head-replaced", revision.withLinearHead(originalId, 5, HEAD_SEED)
                .build(true).artifact());
        var reopened = ModelRevision.open(derived);
        var revisedOuter = use(reopened, "outer/model");
        var revisedInner = revisedOuter.children().getFirst();
        var revisedHead = revisedInner.children().stream().filter(childUse -> childUse.layer().kind().equals("Linear"))
                .findFirst().orElseThrow();
        var output = INPUT.withShape(Shape.of(2, 5));
        assertEquals(outer.anchor(), revisedOuter.anchor());
        assertEquals(inner.anchor(), revisedInner.anchor());
        assertEquals(head.anchor(), revisedHead.anchor());
        assertNotEquals(originalId, revisedHead.useId().orElseThrow());
        for (var boundary : List.of(revisedOuter, revisedInner, revisedHead))
            assertEquals(List.of(output), boundary.layer().outputs());
        assertEquals(List.of(new ValueType.Tensor(output)), derived.program().outputTypes());
        assertTrue(derived.runSection().isEmpty());

        var consumed = Model.builder().inputExact(INPUT).input("side", INPUT).then("outer", nested, "side")
                .named("consumer").identity().build();
        var consumedRevision = ModelRevision.open(roundTrip("nested-repeat-consumed",
                ModelPreparation.inference(consumed, consumed.initialState())));
        var consumedHead = use(consumedRevision, "outer/model").children().getFirst().children().stream()
                .filter(childUse -> childUse.layer().kind().equals("Linear")).findFirst().orElseThrow();
        var diagnostic = assertThrows(IllegalArgumentException.class,
                () -> consumedRevision.withLinearHead(consumedHead.useId().orElseThrow(), 3, HEAD_SEED));
        assertTrue(diagnostic.getMessage().contains("terminal, published Linear"), diagnostic::getMessage);
    }

    @Test void resizingDetachedLinearDoesNotChangeTheImportedGroupsPublishedBoundary() throws IOException {
        var child = Model.builder().inputExact(INPUT).named("projection").linear(3).named("bypass").identity().build();
        var original = ModelRevision.open(ModelPreparation.inference(child, child.initialState()));
        var source = original.authoredSource().orElseThrow();
        var input = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        var bypass = use(original, "bypass").useId().orElseThrow();
        var detached = original.withoutUse(bypass, new ModelStructure.Anchor(List.of(), input)).build(true);
        var savedChild = roundTrip("detached-child", detached.artifact());
        var imported = Model.fromSource(savedChild.program().source().orElseThrow(), savedChild.state());
        var parent = Model.builder().inputExact(INPUT).then("nested", imported).named("outer").identity().build();
        var savedParent = roundTrip("parent-with-detached-child", ModelPreparation.inference(parent, parent.initialState()));
        var revision = ModelRevision.open(savedParent);
        var projection = use(revision, "nested/model").children().getFirst().useId().orElseThrow();
        var result = revision.withLinearWidth(projection, 5).build(true);
        var reopened = ModelRevision.open(roundTrip("resized-detached-projection", result.artifact()));

        var nested = use(reopened, "nested/model");
        var graph = reopened.authoredSource().orElseThrow().graph();
        var outer = use(reopened, "outer");
        var operand = new AuthoredPorts(graph).inputs(outer).getFirst();
        assertEquals(List.of(INPUT), reopened.definition().layer().outputs());
        assertEquals(List.of(graph.value(operand).descriptor()), nested.layer().outputs());
        var widened = INPUT.withShape(Shape.of(2, 5));
        assertEquals(List.of(widened), nested.children().getFirst().layer().outputs());

        var identity = Model.builder().inputExact(INPUT).identity().build();
        var sum = Merging.add("sum", List.of(new Merging.Branch("detached", imported), new Merging.Branch("input", identity)));
        var savedMerge = roundTrip("merge-with-detached-child", ModelPreparation.inference(sum, sum.initialState()));
        var mergeRevision = ModelRevision.open(savedMerge);
        var detachedUse = use(mergeRevision, "sum/detached").children().getFirst().children().getFirst().useId().orElseThrow();
        var widerMerge = mergeRevision.withLinearWidth(detachedUse, 5).build(true).artifact();
        var merged = ModelRevision.open(roundTrip("resized-detached-branch", widerMerge));
        var branch = use(merged, "sum/detached");
        var group = branch.children().getFirst();
        var mergedGraph = merged.authoredSource().orElseThrow().graph();
        var ports = new AuthoredPorts(mergedGraph);
        var mergeInputs = ports.inputs(use(merged, "sum/merge"));
        assertEquals(branch.anchor().orElseThrow().result(), mergeInputs.getFirst());
        assertEquals(List.of(group.anchor().orElseThrow().result()), ports.producer(mergeInputs.getFirst()).inputs());
        assertEquals(List.of(INPUT, INPUT), mergeInputs.stream().map(id -> mergedGraph.value(id).descriptor()).toList());
        assertEquals(List.of(INPUT), merged.definition().layer().outputs());
        assertEquals(List.of(INPUT), branch.layer().outputs());
        assertEquals(List.of(INPUT), group.layer().outputs());
        assertEquals(List.of(widened), group.children().getFirst().layer().outputs());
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
        var resizeError = assertThrows(IllegalArgumentException.class,
                () -> revision.withLinearWidth(first.useId().orElseThrow(), 4));
        assertTrue(resizeError.getMessage().toLowerCase(Locale.ROOT).contains("shared"), resizeError::getMessage);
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

    @Test void keepsTheRenamedCustomSlotAndInitializesOnlyTheNewOwner() throws IOException {
        var calls = new java.util.concurrent.atomic.AtomicInteger();
        var customSeed = 17L;
        var model = classifier("head", ORIGINAL_SEED).withInitialization("head/bias", (entry, seed) -> {
            calls.incrementAndGet();
            return floats(seed, -0.0f, -seed);
        }, customSeed);
        var values = model.initialState(Map.of("head/weight", filled(9, -11)));
        var original = roundTrip("custom", ModelPreparation.inference(model, values));
        var revision = ModelRevision.open(original);
        var oldId = use(revision, "head").useId().orElseThrow();
        var renamed = roundTrip("custom-renamed", revision.withUseName(oldId, "classifier").build(true).artifact());
        var reopened = ModelRevision.open(renamed);
        assertEquals(oldId, use(reopened, "classifier").useId().orElseThrow());
        assertEquals(original.program().source().orElseThrow().stateSlots(), renamed.program().source().orElseThrow().stateSlots());
        assertValues(values, renamed.state(), HEAD);
        var noRecipe = assertThrows(IllegalArgumentException.class, () -> reopened.build(false));
        assertEquals("No authored initializer for state: head/bias", noRecipe.getMessage());

        var built = reopened.withLinearHead(oldId, 3, HEAD_SEED, Set.of("bias")).build(true);
        assertEquals(Set.of("head/weight"), names(built.initialized()));
        assertEquals(Set.of("encoder/weight", "encoder/bias", "head/bias"), names(built.retained()));
        var replaced = roundTrip("custom-replaced-weight", built.artifact());
        var replacedRevision = ModelRevision.open(replaced);
        assertNotEquals(oldId, use(replacedRevision, "classifier").useId().orElseThrow());
        var stillMissing = assertThrows(IllegalArgumentException.class, () -> replacedRevision.build(false));
        assertEquals("No authored initializer for state: head/bias", stillMissing.getMessage());
        assertNotEquals(owner(renamed, "head/weight"), owner(replaced, "head/weight"));
        assertEquals(owner(renamed, "head/bias"), owner(replaced, "head/bias"));
        assertValues(values, replaced.state(), Set.of("head/bias"));
        assertEquals(-1L, classifier("classifier", HEAD_SEED).initialState().data("classifier/weight")
                .mismatch(replaced.state().data("head/weight")));
        assertEquals(1, calls.get(), "only explicitly initializing the original Java model can run its callback");
    }

    private static Model classifier(String head, long seed) {
        return Model.builder().input(INPUT).seed(seed).named("encoder").linear(3).gelu().named(head).linear(3).build();
    }

    private static Model wideClassifier(long width) {
        return Model.builder().input(DataType.FLOAT32, 2, 8, 128)
                .input("ids", new TensorDescriptor(DataType.INT64, Shape.of(3))).seed(ORIGINAL_SEED)
                .named("backbone/encoder").linear(width).named("gelu").gelu()
                .named("selection").gather("ids", 1).named("classifier/head").linear(10).build();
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

    private static byte[] filled(int count, float value) {
        var bytes = ByteBuffer.allocate(Float.BYTES * count).order(ByteOrder.nativeOrder());
        for (int i = 0; i < count; i++) bytes.putFloat(value);
        return bytes.array();
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(Float.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
}
