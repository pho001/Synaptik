package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredRepeatTest {
    private static final TensorDescriptor DATA = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
    private static final ModelRevision.RepeatSettings INDEPENDENT_TWO = new ModelRevision.RepeatSettings(2, false);

    @TempDir Path temp;

    @Test void groupsALinearActivationChainAndKeepsUsesAndStateWhenResizedAfterReopening() throws IOException {
        var linear = Model.builder().inputExact(DATA).seed(41).named("linear").linear(2, false).build();
        var relu = Model.builder().inputExact(DATA).named("relu").relu().build();
        var tail = Model.builder().inputExact(DATA).seed(6).named("tail").linear(2, false).build();
        var draft = empty().withBlockAtPublication(0, "linear", linear, 0, List.of())
                .withBlockAtPublication(0, "relu", relu, 0, List.of())
                .withBlockAtPublication(0, "tail", tail, 0, List.of());
        var reluUse = use(draft, "relu");
        draft = draft.withOutput("bodyExit", reluUse.anchor().orElseThrow());
        var baseline = draft.build(true).artifact();
        var opened = ModelRevision.open(baseline);
        var originalLinear = use(opened, "linear").useId().orElseThrow();
        var originalRelu = reluUse.useId().orElseThrow();
        var originalTail = use(opened, "tail").useId().orElseThrow();
        var grouped = opened.withRepeatedUses(List.of(originalRelu, originalLinear), "stack", INDEPENDENT_TWO);
        var group = use(grouped, "stack");
        var groupId = group.useId().orElseThrow();
        var first = group.children().getFirst();
        var second = group.children().get(1);
        assertEquals(List.of(originalLinear, originalRelu), first.children().subList(0, 2).stream()
                .map(child -> child.useId().orElseThrow()).toList());
        assertNotEquals(originalLinear, second.children().getFirst().useId().orElseThrow());
        var source = grouped.authoredSource().orElseThrow();
        var groupOutput = group.anchor().orElseThrow().result();
        assertEquals(groupOutput, AuthoredDraft.inlet(source, originalTail, 0).value());
        var ports = new AuthoredPorts(source.graph());
        var sideOutput = source.computation().graph().forwardOutputs().get(1);
        assertEquals(groupOutput, ports.producer(sideOutput).inputs().getFirst());
        var firstWeight = first.stateUses().getFirst().slot();
        var secondWeight = second.stateUses().getFirst().slot();
        assertEquals("linear/weight", firstWeight);
        assertNotEquals(source.stateSlots().get(firstWeight).ownerId(), source.stateSlots().get(secondWeight).ownerId());
        assertEquals(baseline.program().source().orElseThrow().stateSlots().get(firstWeight), source.stateSlots().get(firstWeight));
        assertEquals(source.outputNames().size(), source.computation().graph().forwardOutputs().size(),
                "Repeating read-only parameters must not add state update publications");

        var saved = grouped.build(true).artifact();
        assertEquals(-1L, baseline.state().data(firstWeight).mismatch(saved.state().data(firstWeight)));
        assertEquals(-1L, baseline.state().data("tail/weight").mismatch(saved.state().data("tail/weight")));
        var reopened = reopen(saved, "linear-repeat");
        assertEquals(INDEPENDENT_TWO, reopened.repeatSettings(groupId).orElseThrow());
        var resized = reopened.withRepeatSettings(groupId, new ModelRevision.RepeatSettings(3, false));
        var resizedGroup = use(resized, "stack");
        assertEquals(second.useId(), resizedGroup.children().get(1).useId());
        var resizedSource = resized.authoredSource().orElseThrow();
        assertEquals(source.stateSlots().get(secondWeight), resizedSource.stateSlots().get(secondWeight));
        var thirdWeight = resizedGroup.children().get(2).stateUses().getFirst().slot();
        assertNotEquals(source.stateSlots().get(secondWeight).ownerId(), resizedSource.stateSlots().get(thirdWeight).ownerId());
        var resizedArtifact = resized.build(true).artifact();
        assertEquals(-1L, saved.state().data(secondWeight).mismatch(resizedArtifact.state().data(secondWeight)));
        assertEquals(List.of("output_0", "bodyExit"), resizedSource.outputNames());
    }

    @Test void refusesLeakedIntermediateAndChangedCarryDescriptor() {
        var linear = Model.builder().inputExact(DATA).named("linear").linear(2, false).build();
        var relu = Model.builder().inputExact(DATA).named("relu").relu().build();
        var draft = empty().withBlockAtPublication(0, "linear", linear, 0, List.of())
                .withBlockAtPublication(0, "relu", relu, 0, List.of());
        var intermediate = use(draft, "linear");
        var first = intermediate.useId().orElseThrow();
        var second = use(draft, "relu").useId().orElseThrow();
        var leaked = draft.withOutput("intermediate", intermediate.anchor().orElseThrow());
        var privacy = assertThrows(IllegalArgumentException.class,
                () -> leaked.withRepeatedUses(List.of(first, second), "stack", INDEPENDENT_TWO));
        assertTrue(privacy.getMessage().contains("outside the selection"), privacy::getMessage);
        var wide = empty().withBlockAtPublication(0, "wide",
                Model.builder().inputExact(DATA).named("wide").linear(3, false).build(), 0, List.of());
        var mismatch = assertThrows(IllegalArgumentException.class, () -> wide.withRepeatedUses(
                List.of(use(wide, "wide").useId().orElseThrow()), "stack", INDEPENDENT_TWO));
        assertTrue(mismatch.getMessage().contains("same logical descriptor"), mismatch::getMessage);
    }

    @Test void findsTheChainInRewiredDataOrderInsteadOfRootDisplayOrder() {
        var relu = Model.builder().inputExact(DATA).named("relu").relu().build();
        var sigmoid = Model.builder().inputExact(DATA).named("sigmoid").sigmoid().build();
        var draft = empty().withBlockAtPublication(0, "relu", relu, 0, List.of())
                .withBlockAtPublication(0, "sigmoid", sigmoid, 0, List.of());
        var firstCard = use(draft, "relu").useId().orElseThrow();
        var secondCard = use(draft, "sigmoid").useId().orElseThrow();
        var input = new ModelStructure.Anchor(List.of(), draft.authoredSource().orElseThrow().graph().inputs().getFirst());
        var detached = draft.withOperand(secondCard, 0, input);
        var disconnected = assertThrows(IllegalArgumentException.class,
                () -> detached.withRepeatedUses(List.of(firstCard, secondCard), "stack", INDEPENDENT_TWO));
        assertTrue(disconnected.getMessage().contains("one connected Repeat chain"), disconnected::getMessage);
        var wired = detached.withOperand(firstCard, 0, use(detached, "sigmoid").anchor().orElseThrow());
        var published = wired.withPublication(0, use(wired, "relu").anchor().orElseThrow());
        var grouped = published.withRepeatedUses(List.of(firstCard, secondCard), "stack", INDEPENDENT_TWO);
        var body = use(grouped, "stack").children().getFirst().children();
        assertEquals(List.of(secondCard, firstCard), body.subList(0, 2).stream().map(child -> child.useId().orElseThrow()).toList());
    }

    @Test void retypesTheCarryThroughBothPositiveAndZeroRepeat() {
        var linear = Model.builder().inputExact(DATA).named("linear").linear(2, false).build();
        var draft = empty().withBlockAtPublication(0, "linear", linear, 0, List.of());
        var grouped = draft.withRepeatedUses(List.of(use(draft, "linear").useId().orElseThrow()), "stack", INDEPENDENT_TWO);
        var groupId = use(grouped, "stack").useId().orElseThrow();
        var next = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2));
        var positive = grouped.withInputShapes(List.of(next.shape()));
        var positiveUse = use(positive, "stack");
        assertEquals(List.of(next), positiveUse.layer().inputs());
        assertEquals(List.of(next), positiveUse.layer().outputs());
        assertEquals(List.of(next), positiveUse.children().get(1).layer().outputs());
        assertEquals(next, positive.build(true).model().orElseThrow().outputDescriptor());

        var zero = grouped.withRepeatSettings(groupId, new ModelRevision.RepeatSettings(0, true))
                .withInputShapes(List.of(next.shape()));
        var zeroUse = use(zero, "stack");
        assertEquals(List.of(next), zeroUse.layer().inputs());
        assertEquals(List.of(next), zeroUse.layer().outputs());
        assertEquals(next, zero.build(true).model().orElseThrow().outputDescriptor());
    }

    @Test void rejectsOversizedRepeatBeforeUnrolling() {
        var relu = Model.builder().inputExact(DATA).named("relu").relu().build();
        var draft = empty().withBlockAtPublication(0, "relu", relu, 0, List.of());
        var id = use(draft, "relu").useId().orElseThrow();
        var oversized = new ModelRevision.RepeatSettings(10_000_000, true);
        var create = assertThrows(IllegalArgumentException.class,
                () -> draft.withRepeatedUses(List.of(id), "stack", oversized));
        assertTrue(create.getMessage().contains("65,536-node authoring limit"), create::getMessage);
        var grouped = draft.withRepeatedUses(List.of(id), "stack", INDEPENDENT_TWO);
        var groupId = use(grouped, "stack").useId().orElseThrow();
        var resize = assertThrows(IllegalArgumentException.class, () -> grouped.withRepeatSettings(groupId, oversized));
        assertTrue(resize.getMessage().contains("65,536-node authoring limit"), resize::getMessage);
    }

    @Test void budgetsIndependentAndUnrelatedStateWithoutAllocatingWeightBytes() {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4096));
        var body = Model.builder().inputExact(data).named("body").linear(4096, false).build().source().orElseThrow();
        var outside = Model.builder().inputExact(data).named("outside").linear(4096, false).build().source().orElseThrow();
        var empty = AuthoredDraft.empty(List.of(data, data), List.of("data", "side"), PrecisionPolicy.FLOAT32);
        var bodyOnly = AuthoredDraft.append(empty, "body", body, List.of(empty.graph().inputs().getFirst()), null).source();
        var bodyId = bodyOnly.structure().children().getFirst().useId().orElseThrow();
        var over = assertThrows(IllegalArgumentException.class, () -> AuthoredRepeat.group(bodyOnly, "stack", List.of(bodyId),
                new ModelRevision.RepeatSettings(16, false)));
        assertTrue(over.getMessage().contains("Repeat state cannot be saved"), over::getMessage);
        assertInstanceOf(IOException.class, over.getCause());
        var independent = AuthoredRepeat.group(bodyOnly, "stack", List.of(bodyId), new ModelRevision.RepeatSettings(15, false));
        assertEquals(960L << 20, independent.computation().schema().entries().stream().mapToLong(StateEntry::byteSize).sum());
        assertEquals(bodyOnly.stateSlots().get("body/weight"), independent.stateSlots().get("body/weight"));

        var both = AuthoredDraft.append(bodyOnly, "outside", outside, List.of(bodyOnly.graph().inputs().get(1)), null).source();
        var shared = AuthoredRepeat.group(both, "stack", List.of(bodyId), new ModelRevision.RepeatSettings(17, true));
        var byName = shared.computation().schema().entries();
        assertEquals(List.of("body/weight", "outside/weight"), byName.stream().map(StateEntry::name).toList());
        assertEquals(128L << 20, byName.stream().mapToLong(StateEntry::byteSize).sum());
        var repeatId = shared.structure().children().getFirst().useId().orElseThrow();
        var alongside = assertThrows(IllegalArgumentException.class, () -> AuthoredRepeat.configure(shared, repeatId,
                new ModelRevision.RepeatSettings(15, false)));
        assertTrue(alongside.getMessage().contains("Repeat state cannot be saved"), alongside::getMessage);
    }

    @Test void independentRngUsesDifferentKeysAndSharedRngThreadsUpdatesUntilTheIdentityReplacesIt() throws IOException {
        var dropout = Model.builder().inputExact(DATA).seed(9).named("draw").dropout(.5).build();
        var draft = empty().withBlockAtPublication(0, "draw", dropout, 0, List.of());
        var independent = draft.withRepeatedUses(List.of(use(draft, "draw").useId().orElseThrow()), "stack", INDEPENDENT_TWO);
        var independentArtifact = independent.build(true).artifact();
        var group = use(independent, "stack");
        var id = group.useId().orElseThrow();
        var firstSlot = group.children().getFirst().stateUses().getFirst().slot();
        var secondSlot = group.children().get(1).stateUses().getFirst().slot();
        assertNotEquals(independentArtifact.state().data(firstSlot).get(ValueLayout.JAVA_LONG_UNALIGNED, 0),
                independentArtifact.state().data(secondSlot).get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
        var shared = reopen(independentArtifact, "rng-repeat")
                .withRepeatSettings(id, new ModelRevision.RepeatSettings(2, true));
        var source = shared.authoredSource().orElseThrow();
        assertEquals(List.of(firstSlot), source.computation().schema().entries().stream().map(StateEntry::name).toList());
        var sharedGroup = use(shared, "stack");
        var firstUpdate = sharedGroup.children().getFirst().children().getLast().anchor().orElseThrow().result();
        var lastUpdate = sharedGroup.children().get(1).children().getLast().anchor().orElseThrow().result();
        var ports = new AuthoredPorts(source.graph());
        var producer = ports.producer(ports.producer(lastUpdate).inputs().getFirst());
        assertInstanceOf(GraphOperation.If.class, producer.operation());
        assertTrue(producer.inputs().contains(firstUpdate));
        var binding = source.computation().bindings().getFirst();
        assertEquals(lastUpdate, source.computation().graph().forwardOutputs().get(binding.updateIndex().orElseThrow()));
        var sharedArtifact = shared.build(true).artifact();
        assertEquals(-1L, independentArtifact.state().data(firstSlot).mismatch(sharedArtifact.state().data(firstSlot)));

        var zero = reopen(sharedArtifact, "shared-rng-repeat").withRepeatSettings(id, new ModelRevision.RepeatSettings(0, true));
        var identity = reopen(zero.build(true).artifact(), "identity-repeat");
        var zeroSource = identity.authoredSource().orElseThrow();
        assertTrue(zeroSource.computation().schema().entries().isEmpty());
        var zeroPorts = new AuthoredPorts(zeroSource.graph());
        var inlet = zeroSource.graph().inputs().get(zeroSource.inputs().getFirst().graphInputIndex());
        assertTrue(AuthoredModelEdit.isAliasOf(zeroPorts, zeroSource.computation().graph().forwardOutputs().getFirst(), inlet));
        assertTrue(zeroSource.graph().nodes().stream().allMatch(node -> node.operation() instanceof GraphOperation.Alias));
        assertEquals(id, use(identity, "stack").useId().orElseThrow());
        assertEquals(new ModelRevision.RepeatSettings(0, true), identity.repeatSettings(id).orElseThrow());
        var terminal = assertThrows(IllegalArgumentException.class, () -> identity.withRepeatSettings(id, INDEPENDENT_TWO));
        assertTrue(terminal.getMessage().contains("no longer has a body"), terminal::getMessage);
    }

    @Test void leavesAnExistingCanonicalZeroRepeatOutsideTheManagedSettings() {
        var skip = ControlFlow.repeat("canonical", 0, Model.builder().inputExact(DATA).relu().build());
        var draft = empty().withBlockAtPublication(0, "canonical", skip, 0, List.of());
        var id = use(draft, "canonical").useId().orElseThrow();
        assertTrue(draft.repeatSettings(id).isEmpty());
        var refused = assertThrows(IllegalArgumentException.class, () -> draft.withRepeatSettings(id, INDEPENDENT_TWO));
        assertTrue(refused.getMessage().contains("not an authored repeat group"), refused::getMessage);
        var source = draft.authoredSource().orElseThrow();
        var inlet = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        assertTrue(AuthoredModelEdit.isAliasOf(new AuthoredPorts(source.graph()), source.computation().graph().forwardOutputs().getFirst(), inlet));
    }

    private static ModelRevision empty() {
        return ModelRevision.createNative(List.of(DATA), PrecisionPolicy.FLOAT32);
    }

    private ModelRevision reopen(ModelArtifact artifact, String name) throws IOException {
        var path = temp.resolve(name + ".synmodel");
        Artifacts.save(path, artifact);
        return ModelRevision.open(Artifacts.load(path));
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return revision.definition().children().stream().filter(child -> child.layer().name().equals(name)).findFirst().orElseThrow();
    }
}
