package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.TensorBlocks;
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredDraftTest {
    private static final TensorDescriptor DATA = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));

    @TempDir Path temp;

    @Test void refusesAnInsertionThatWouldRetypeAnExistingConsumerAndLeavesTheDraftUsable() {
        var first = Model.builder().inputExact(DATA).named("first").linear(2, false).build();
        var widening = Model.builder().inputExact(DATA).named("wide").linear(3, false).build();
        var draft = ModelRevision.createNative(List.of(DATA), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "first", first, 0, List.of());
        var use = use(draft, "first").useId().orElseThrow();
        assertTrue(draft.canInsertBeforeUse(use, 0));
        assertTrue(draft.isTerminalLinear(use));
        var resized = draft.withLinearWidth(use, 5).build(true);
        assertEquals(Shape.of(1, 5), resized.model().orElseThrow().outputDescriptor().shape());
        assertEquals(use, use(ModelRevision.open(resized.artifact()), "first").useId().orElseThrow());
        var error = assertThrows(IllegalArgumentException.class,
                () -> draft.withBlockBeforeUse(use, 0, "wide", widening, 0, List.of()));
        assertTrue(error.getMessage().contains("preserve the consumer's inlet descriptor"), error::getMessage);
        var after = draft.withBlockAtPublication(0, "wide", widening, 0, List.of()).build(true);
        assertEquals(Shape.of(1, 3), after.model().orElseThrow().outputDescriptor().shape());
        assertEquals(-1L, first.initialState().data("first/weight").mismatch(after.artifact().state().data("first/weight")));
    }

    @Test void newUsesCanBeRewiredAndRemovedAfterAuthoringAndReopening() throws IOException {
        var linear = Model.builder().inputExact(DATA).named("affine").linear(2, false).build();
        var relu = Model.builder().inputExact(DATA).named("rectify").relu().build();
        var draft = ModelRevision.createNative(List.of(DATA, DATA), List.of("a", "b"), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "affine", linear, 0, List.of())
                .withBlockAtPublication(0, "rectify", relu, 0, List.of());
        var source = draft.authoredSource().orElseThrow();
        var other = source.graph().inputs().get(source.inputs().getLast().graphInputIndex());
        var from = new ModelStructure.Anchor(List.of(), other);
        var document = temp.resolve("typed.synmodel");
        Artifacts.save(document, draft.withOperand(use(draft, "affine").useId().orElseThrow(), 0, from).build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(document));
        var inserted = use(reopened, "rectify").useId().orElseThrow();
        assertTrue(reopened.canRemoveUse(inserted));
        var edited = reopened.withoutUse(inserted).build(true);
        var result = edited.artifact().program().source().orElseThrow();
        var affine = use(ModelRevision.open(edited.artifact()), "affine");
        var ports = new AuthoredPorts(result.graph());
        assertEquals(result.graph().inputs().get(result.inputs().getLast().graphInputIndex()),
                ports.producer(ports.inputs(affine).getFirst()).inputs().getFirst());
        assertEquals(List.of("output_0", "output_1"), result.outputNames());
        assertEquals(-1L, linear.initialState().data("affine/weight").mismatch(edited.artifact().state().data("affine/weight")));
    }

    @Test void insertsAtThePublicationOfAnOrganizationalSequentialRoot() throws IOException {
        var model = Model.builder().inputExact(DATA).named("affine").linear(2, false).build();
        var source = model.source().orElseThrow();
        var root = source.structure();
        var organizational = new ModelStructure(root.layer(), root.children(), root.attributes(),
                Optional.empty(), root.stateUses(), Optional.empty());
        var idless = new Model.Source(source.computation(), organizational, source.precision(), source.inputs(),
                source.outputNames(), source.modeInputIndex(), source.stateSlots());
        var learned = model.initialState();
        var original = temp.resolve("organizational.synmodel");
        Artifacts.save(original, ModelPreparation.inference(Model.fromSource(idless, learned), learned));

        var revision = ModelRevision.open(Artifacts.load(original));
        assertEquals(List.of(0), revision.editablePublications());
        var layer = Model.builder().inputExact(DATA).named("rectify").relu().build();
        var edited = temp.resolve("rectified.synmodel");
        Artifacts.save(edited, revision.withBlockAtPublication(0, "rectify", layer, 0, List.of()).build(true).artifact());

        var stored = Artifacts.load(edited);
        var reopened = ModelRevision.open(stored);
        var updated = reopened.authoredSource().orElseThrow();
        var ports = new AuthoredPorts(updated.graph());
        var publication = updated.computation().graph().forwardOutputs().getFirst();
        assertEquals(List.of(use(reopened, "rectify").anchor().orElseThrow().result()), ports.producer(publication).inputs());
        assertEquals(use(revision, "affine").useId(), use(reopened, "affine").useId());
        assertEquals(source.outputNames(), updated.outputNames());
        assertEquals(-1L, learned.data("affine/weight").mismatch(stored.state().data("affine/weight")));
    }

    @Test void refusesAnInsertionAtADescriptorOnlyBoundary() {
        var zeros = Model.builder().inputExact(DATA).named("zeros").zerosLike().build();
        var activation = Model.builder().inputExact(DATA).named("activation").relu().build();
        var draft = ModelRevision.createNative(List.of(DATA), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "zeros", zeros, 0, List.of());
        var id = use(draft, "zeros").useId().orElseThrow();
        assertFalse(draft.canInsertBeforeUse(id, 0));
        var error = assertThrows(IllegalArgumentException.class,
                () -> draft.withBlockBeforeUse(id, 0, "activation", activation, 0, List.of()));
        assertTrue(error.getMessage().contains("does not feed a block result"), error::getMessage);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void reconnectsAndRemovesASavedCompositeButProtectsItsIndependentlyPublishedChild(boolean merge) throws IOException {
        var relu = Model.builder().inputExact(DATA).named("first").relu().build();
        var composite = merge ? Merging.add("fork", List.of(new Merging.Branch("left", relu), new Merging.Branch("right", relu)))
                : Model.builder().inputExact(DATA).named("first").relu().named("second").relu().build();
        var original = ModelRevision.createNative(List.of(DATA, DATA), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "combined", composite, 0, List.of());
        var document = temp.resolve("composite.synmodel");
        Artifacts.save(document, original.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(document));
        var block = use(reopened, "combined");
        var id = block.useId().orElseThrow();
        var graph = reopened.authoredSource().orElseThrow().graph();
        assertTrue(reopened.canInsertBeforeUse(id, 0));
        var reconnected = reopened.withOperand(id, 0, new ModelStructure.Anchor(List.of(), graph.inputs().getLast()));
        assertTrue(reconnected.canRemoveUse(id));
        var bypass = reconnected.withoutUse(id).build(true).artifact().program().source().orElseThrow();
        var ports = new AuthoredPorts(bypass.graph());
        var first = ports.producer(bypass.computation().graph().forwardOutputs().getFirst());
        assertEquals(List.of(bypass.graph().inputs().getLast()), first.inputs());

        var child = block.children().stream().filter(use -> !use.layer().kind().startsWith("Scope") && use.anchor().isPresent())
                .findFirst().orElseThrow();
        var publishedChild = reopened.withOutput("intermediate", child.anchor().orElseThrow());
        assertFalse(publishedChild.canInsertBeforeUse(id, 0));
        assertFalse(publishedChild.canRemoveUse(id));
    }

    @Test void scalarConcatRejectsAnInvalidAxisAsAnIncompatibleBlock() {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var error = assertThrows(IllegalArgumentException.class, () ->
                TensorBlocks.primitive("join", List.of(scalar, scalar), new IndexOperation.Concat(-1), PrecisionPolicy.FLOAT32));
        assertTrue(error.getMessage().contains("Invalid axis"), error::getMessage);
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return revision.definition().children().stream().filter(child -> child.layer().name().equals(name)).findFirst().orElseThrow();
    }
}
