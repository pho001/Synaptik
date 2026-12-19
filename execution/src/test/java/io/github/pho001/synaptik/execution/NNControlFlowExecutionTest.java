package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.io.IOException;
import java.nio.file.Path;
import java.util.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

/** Public NN composition exercised through native capture, AD, lowering, execution and persistence. */
class NNControlFlowExecutionTest {
    private static final TensorDescriptor SCALAR = descriptor();
    private static final TensorDescriptor VECTOR = descriptor(1);
    private static final TensorDescriptor INTEGER = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    @TempDir Path directory;

    @Test void conditionalSelectsStateAndGradientsWithoutEnteringTheSingularInactiveBranch() {
        Affine left = affine(2, 1), right = affine(5, 10);
        Model model = Model.builder().input(VECTOR)
                .conditional("gate", values -> values.getFirst().sum().greaterThan(number(0)),
                        left.model(), right.model().then(value -> value.neg().log())).build();
        Tensor x = Tensor.input(VECTOR);
        ForwardResult forward = model.forward(x, ForwardMode.TRAINING);
        Gradients gradients = forward.output().sum().backward();
        List<Tensor> roots = List.of(forward.output(), gradients.get(left.weight()), gradients.get(right.weight()),
                update(model, forward, left.offset()), update(model, forward, right.offset()));
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            assertValues(execution.compute(roots, bindings(model, List.of(x), List.of(vector(3)))),
                    new double[][]{{7}, {3}, {0}, {2}, {10}});
            assertValues(execution.compute(roots, bindings(model, List.of(x), List.of(vector(-3)))),
                    new double[][]{{Math.log(5)}, {0}, {.6}, {1}, {11}});
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopenedAuthoredConditionalTrainsOnlyTheSelectedBranchOfSharedState(String backend) throws IOException {
        var offset = Tensor.input(SCALAR);
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var weight = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry("offset", StateRole.BUFFER, SCALAR),
                new StateEntry("rng", StateRole.RNG, rng.descriptor()),
                new StateEntry("weight", StateRole.PARAMETER, SCALAR)));
        var shared = Map.of("offset", offset, "rng", rng, "weight", weight);
        var model = ControlFlow.conditional("choose", List::getLast,
                conditionalStep(schema, shared, true), conditionalStep(schema, shared, false));

        String rngName = "choose/true/rng";
        var initial = model.initialState(Map.of("choose/true/offset", scalar(10).toByteArray(),
                rngName, HostValue.longs(Shape.of(2), 41, 7).toByteArray(),
                "choose/true/weight", scalar(2).toByteArray()));
        var path = directory.resolve("shared-conditional.synmodel");
        var objective = new ModelPreparation.Objective(0, SCALAR, (prediction, target) -> prediction.sum().mul(target), Map.of());
        Artifacts.save(path, ModelPreparation.training(model, initial, objective, Optional.empty(),
                new Sgd(.125), false, Optional.empty()));
        var reopened = Artifacts.load(path);
        var source = ModelRevision.open(reopened).authoredSource().orElseThrow();
        assertEquals("choose", source.structure().layer().name());
        assertEquals("Conditional", source.structure().layer().kind());
        assertEquals(Set.of("choose/true/offset", rngName, "choose/true/weight"), source.stateSlots().keySet());
        assertTrue(source.graph().nodes().stream().anyMatch(node -> node.operation() instanceof GraphOperation.If));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(reopened).compileTraining()) {
            assertArrayEquals(new double[]{16}, session.run(List.of(vector(3), bool(true), scalar(1))).toDoubleArray());
            var selectedTrue = session.modelSnapshot();
            assertState(selectedTrue, model, offset, 12);
            assertState(selectedTrue, model, weight, 1.625);
            assertArrayEquals(new long[]{41, 8}, HostValue.copyOf(rng.descriptor(), selectedTrue.data(rngName)).toLongArray());

            assertArrayEquals(new double[]{21.75}, session.run(List.of(vector(3), bool(false), scalar(1))).toDoubleArray());
            var selectedFalse = session.modelSnapshot();
            assertState(selectedFalse, model, offset, 9);
            assertState(selectedFalse, model, weight, .875);
            assertArrayEquals(new long[]{41, 11}, HostValue.copyOf(rng.descriptor(), selectedFalse.data(rngName)).toLongArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopensAnOperandEditInOnlyOneAuthoredConditionalRegion(String backend) throws IOException {
        var readFlag = pure(List.of(VECTOR, VECTOR, BOOL), (values, state, mode) -> ForwardResult.of(values.getLast()));
        var predicate = Model.builder().inputExact(VECTOR).input("side", VECTOR).input("flag", BOOL)
                .then("decision", readFlag, "side", "flag").build();
        var model = ControlFlow.conditional("route", predicate, identityBranch(), identityBranch());
        var path = directory.resolve("original-conditional.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var original = ModelRevision.open(Artifacts.load(path));
        var source = original.authoredSource().orElseThrow();
        var structure = source.structure();
        assertEquals(model.source().orElseThrow().structure(), structure);
        var trueUse = structure.children().get(1).children().getFirst();
        var falseUse = structure.children().get(2).children().getFirst();
        assertEquals("route/true/pass", trueUse.layer().name());
        assertEquals("route/false/pass", falseUse.layer().name());

        var trueAnchor = trueUse.anchor().orElseThrow();
        var falseAnchor = falseUse.anchor().orElseThrow();
        var ifId = trueAnchor.region().getFirst().enclosingNode();
        assertEquals(List.of(new ModelStructure.RegionStep(ifId, "whenTrue")), trueAnchor.region());
        assertEquals(List.of(new ModelStructure.RegionStep(ifId, "whenFalse")), falseAnchor.region());
        var before = assertInstanceOf(GraphOperation.If.class, source.graph().node(ifId).operation());
        var trueGraph = before.whenTrue().graph();
        var falseGraph = before.whenFalse().graph();
        var trueNode = new AuthoredPorts(trueGraph).producer(trueAnchor.result());
        var falseNode = new AuthoredPorts(falseGraph).producer(falseAnchor.result());
        assertInstanceOf(GraphOperation.Alias.class, trueNode.operation());
        assertInstanceOf(GraphOperation.Alias.class, falseNode.operation());
        assertNotEquals(trueUse.useId().orElseThrow(), falseUse.useId().orElseThrow());
        assertEquals(trueAnchor.result(), falseAnchor.result());
        assertEquals(trueNode.id(), falseNode.id());
        assertEquals(List.of(trueGraph.inputs().getFirst()), trueNode.inputs());
        assertEquals(List.of(falseGraph.inputs().getFirst()), falseNode.inputs());

        var alternate = new ModelStructure.Anchor(trueAnchor.region(), trueGraph.inputs().get(1));
        var siblingAlternate = new ModelStructure.Anchor(falseAnchor.region(), falseGraph.inputs().get(1));
        assertEquals(alternate.result(), siblingAlternate.result());
        assertEquals(trueGraph.value(trueAnchor.result()).descriptor(), trueGraph.value(alternate.result()).descriptor());
        var useId = trueUse.useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> original.withOperand(useId, 0, siblingAlternate));

        var edited = directory.resolve("edited-conditional.synmodel");
        Artifacts.save(edited, original.withOperand(useId, 0, alternate).build(true).artifact());
        var artifact = Artifacts.load(edited);
        var reopened = ModelRevision.open(artifact).authoredSource().orElseThrow();
        assertEquals(structure, reopened.structure());
        var after = assertInstanceOf(GraphOperation.If.class, reopened.graph().node(ifId).operation());
        assertEquals(before.whenFalse(), after.whenFalse());
        assertEquals(new GraphNode(trueNode.id(), trueNode.operation(), List.of(alternate.result()), trueNode.outputs()),
                after.whenTrue().graph().node(trueNode.id()));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(artifact).compileInference()) {
            assertValues(session.run(List.of(vector(3), vector(11), bool(true))), new double[][]{{11}});
            assertValues(session.run(List.of(vector(3), vector(11), bool(false))), new double[][]{{3}});
        }
    }

    @Test void sharedRepeatAccumulatesGradientsAndThreadsStateInsteadOfDuplicatingParameters() {
        Affine block = affine(2, 1);
        Model model = Model.builder().input(VECTOR).repeat("stack", 3, block.model()).build();
        Tensor x = Tensor.input(VECTOR);
        ForwardResult forward = model.forward(x, ForwardMode.TRAINING);
        Tensor first = forward.output().sum().backward().get(block.weight());
        Tensor second = first.backward().get(block.weight());
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            var values = bindings(model, List.of(x), List.of(vector(3)));
            assertValues(execution.compute(List.of(forward.output(), update(model, forward, block.offset()), first, second), values),
                    new double[][]{{35}, {4}, {42}, {38}});
            assertArrayEquals(new double[]{31}, execution.compute(model.forward(x), values).toDoubleArray());
            var independent = new ArrayList<Affine>();
            Model untied = ControlFlow.repeat("untied", 2, index -> {
                Affine fresh = affine(2, 1);
                independent.add(fresh);
                return fresh.model();
            });
            ForwardResult separate = untied.forward(x, ForwardMode.TRAINING);
            Gradients gradients = separate.output().sum().backward();
            assertValues(execution.compute(List.of(separate.output(), gradients.get(independent.get(0).weight()),
                            gradients.get(independent.get(1).weight()), update(untied, separate, independent.get(0).offset()),
                            update(untied, separate, independent.get(1).offset())),
                    bindings(untied, List.of(x), List.of(vector(3)))),
                    new double[][]{{15}, {6}, {7}, {2}, {2}});
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void nativeDraftRepeatThreadsOneRunningMeanAndCanBecomeAnIdentity(String backend) throws IOException {
        var input = descriptor(2, 1);
        var norm = Model.builder().precision(PrecisionPolicy.FLOAT64).inputExact(input).named("norm")
                .batchNorm(1, .5, 1).build();
        var original = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT64)
                .withBlockAtPublication(0, "norm", norm, 0, List.of());
        var use = original.definition().children().getFirst().useId().orElseThrow();
        var shared = original.withRepeatedUses(List.of(use), "loop", new ModelRevision.RepeatSettings(2, true));
        Path file = directory.resolve("native-shared.synmodel");
        Artifacts.save(file, shared.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(file));
        var repeat = reopened.definition().children().getFirst();
        assertEquals(4, repeat.layer().stateNames().size());
        var runningMean = repeat.layer().stateNames().stream().filter(name -> name.endsWith("/runningMean")).findFirst().orElseThrow();
        var data = HostValue.doubles(input.shape(), 0, 4);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var built = reopened.build(true);
            try (var inference = execution.load(built.artifact()).compileInference()) {
                assertValues(inference.run(List.of(data)), new double[][]{{0, 2}});
            }
            var model = built.model().orElseThrow();
            var formal = Tensor.input(input);
            var forward = model.forward(formal, ForwardMode.TRAINING);
            assertValues(execution.compute(List.of(forward.output(), forward.updates().get(runningMean)),
                    bindings(model, List.of(formal), List.of(data))), new double[][]{{-2.0 / 3, 2.0 / 3}, {.5}});

            Path zero = directory.resolve("native-zero.synmodel");
            Artifacts.save(zero, reopened.withRepeatSettings(repeat.useId().orElseThrow(),
                    new ModelRevision.RepeatSettings(0, true)).build(true).artifact());
            var identity = Artifacts.load(zero);
            assertTrue(identity.state().schema().entries().isEmpty());
            try (var inference = execution.load(identity).compileInference()) {
                assertValues(inference.run(List.of(data)), new double[][]{{0, 4}});
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopenedAuthoredSharedRepeatThreadsBothPortsAndState(String backend) throws IOException {
        var model = ControlFlow.repeat("shared", 2, tupleStep(1, 41));
        String rng = "shared/0/rng";
        var initial = model.initialState(Map.of(rng, HostValue.longs(Shape.of(2), 41, 7).toByteArray()));
        var revision = saveRepeat("shared", model, initial);
        assertIterations(model, revision, "shared", true);
        assertReopenedRepeat(backend, revision, new double[][]{{8}, {25}}, new double[][]{{18}, {36}},
                Map.of("shared/0/offset", scalar(16), rng, HostValue.longs(Shape.of(2), 41, 9)));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopenedAuthoredFactoryRepeatKeepsIndependentStateWithoutCallingTheFactoryAgain(String backend)
            throws IOException {
        var constructed = new ArrayList<Integer>();
        var model = ControlFlow.repeat("factory", 2, index -> {
            constructed.add(index);
            return tupleStep(1 + 4 * index, 41 + index);
        });
        assertEquals(List.of(0, 1), constructed);
        var revision = saveRepeat("factory", model, model.initialState());
        var source = assertIterations(model, revision, "factory", false);
        assertNotEquals(source.stateSlots().get("factory/0/offset").ownerId(),
                source.stateSlots().get("factory/1/offset").ownerId());
        assertReopenedRepeat(backend, revision, new double[][]{{12}, {29}}, new double[][]{{12}, {29}},
                Map.of("factory/0/offset", scalar(4), "factory/0/rng", HostValue.longs(Shape.of(2), 41, 1),
                        "factory/1/offset", scalar(17), "factory/1/rng", HostValue.longs(Shape.of(2), 42, 1)));
        assertEquals(List.of(0, 1), constructed);
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopenedAuthoredFluentRepeatSelectsASecondPortFromTheLastIteration(String backend) throws IOException {
        var model = Model.builder().inputExact(VECTOR).input("side", VECTOR)
                .repeat("selected", 2, tupleStep(1, 41), 1, "side").build();
        var revision = saveRepeat("projected", model, model.initialState());
        var projection = revision.authoredSource().orElseThrow().structure().children().getFirst();
        assertEquals("Projection", projection.layer().kind());
        assertEquals("1", projection.attributes().get("outputIndex"));
        assertReopenedRepeat(backend, revision, new double[][]{{25}}, new double[][]{{29}},
                Map.of("selected/0/offset", scalar(16), "selected/0/rng", HostValue.longs(Shape.of(2), 41, 2)));
    }

    @ParameterizedTest
    @CsvSource({"xla,false", "iree,false", "xla,true", "iree,true"})
    void ignoresPublicationsDuringInferenceEvenWhenAnImportedModeGuardReturnsAnotherBuffer(
            String backend, boolean includeGuard) throws IOException {
        var x = Tensor.input(SCALAR);
        var buffer = Tensor.input(SCALAR);
        var formals = new ArrayList<>(List.of(x, buffer));
        var entries = new ArrayList<>(List.of(new StateEntry("buffer", StateRole.BUFFER, SCALAR)));
        var states = new LinkedHashMap<>(Map.of("buffer", buffer));
        var bytes = new LinkedHashMap<>(Map.of("buffer", scalar(10).toByteArray()));
        var modePort = OptionalInt.empty();
        var update = buffer.add(number(1));
        if (includeGuard) {
            var mode = Tensor.input(DataType.BOOL, Shape.scalar());
            var spare = Tensor.input(SCALAR);
            modePort = OptionalInt.of(formals.size());
            formals.add(mode);
            formals.add(spare);
            entries.add(new StateEntry("spare", StateRole.BUFFER, SCALAR));
            states.put("spare", spare);
            bytes.put("spare", scalar(99).toByteArray());
            var active = List.of(Tensor.input(SCALAR), Tensor.input(SCALAR));
            var inactive = List.of(Tensor.input(SCALAR), Tensor.input(SCALAR));
            update = If.apply(mode, List.of(buffer, spare),
                    FunctionBody.recomputing(active, List.of(active.getFirst().add(number(1)))),
                    FunctionBody.recomputing(inactive, List.of(inactive.getLast()))).getFirst();
        }
        var schema = new StateSchema(entries);
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(x.add(buffer))).withInputs(formals),
                schema, states, Map.of("buffer", update));
        var root = new ModelStructure(new LayerInfo("tuple", "Sequential", List.of(SCALAR), List.of(SCALAR),
                List.copyOf(states.keySet())), List.of(), Map.of());
        var slots = new LinkedHashMap<String, Model.StateSlot>();
        for (String name : states.keySet())
            slots.put(name, new Model.StateSlot(UUID.randomUUID(), name, false, Optional.empty()));
        var specification = new Model.Source(graph, root, PrecisionPolicy.FLOAT64,
                List.of(new Model.DataInput("x", 0, Model.InputPolicy.EXACT)), List.of("output"), modePort, slots);
        var model = ControlFlow.repeat("repeat", 2, Model.fromSource(specification, StateSnapshot.of(schema, bytes)));
        var revision = saveRepeat("mode-independent", model, model.initialState());
        var steps = revision.definition().children();
        assertEquals(2L, steps.stream().map(step -> step.useId().orElseThrow()).distinct().count());

        var reopened = revision.build(true);
        var rebound = reopened.model().orElseThrow();
        var argument = Tensor.input(SCALAR);
        var forward = rebound.forward(argument, ForwardMode.TRAINING);
        assertEquals(Set.of("repeat/0/buffer"), forward.updates().keySet());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(reopened.artifact()).compileInference()) {
                assertValues(session.run(List.of(scalar(0))), new double[][]{{20}});
            }
            assertValues(execution.compute(List.of(forward.output(), forward.updates().get("repeat/0/buffer")),
                    bindings(rebound, List.of(argument), List.of(scalar(0)))), new double[][]{{21}, {12}});
        }
    }

    @Test void preservesTensorIdentityOfAnImportedBranchAliasThroughRepeatAndReload() throws IOException {
        var mode = new ValueId(0);
        var data = new ValueId(1);
        var result = new ValueId(2);
        var local = new GraphValue(mode, SCALAR);
        var unchanged = new GraphRegion(new Graph(List.of(local), List.of(), List.of(mode), List.of(mode)),
                List.of(mode), List.of());
        var alias = new GraphRegion(new Graph(List.of(local, new GraphValue(data, SCALAR)),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.Alias(), List.of(mode), List.of(data))),
                List.of(mode), List.of(data)), List.of(data), List.of());
        var graph = new Graph(List.of(new GraphValue(mode, new TensorDescriptor(DataType.BOOL, Shape.scalar())),
                new GraphValue(data, SCALAR), new GraphValue(result, SCALAR)),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.If(unchanged, alias),
                        List.of(mode, data), List.of(result))), List.of(mode, data), List.of(result));
        var schema = new StateSchema(List.of());
        var computation = new StatefulGraph(new CapturedGraph(graph, List.of(result), List.of()), schema, List.of(), 1);
        var root = new ModelStructure(new LayerInfo("identity", "Sequential", List.of(SCALAR), List.of(SCALAR),
                List.of()), List.of(), Map.of());
        var source = new Model.Source(computation, root, PrecisionPolicy.FLOAT64,
                List.of(new Model.DataInput("x", 1, Model.InputPolicy.EXACT)), List.of("output"), OptionalInt.of(0), Map.of());
        var state = StateSnapshot.of(schema, Map.of());
        var block = Model.fromSource(source, state);
        var argument = Tensor.input(SCALAR);
        assertSame(argument, block.forward(argument));
        var repeated = ControlFlow.repeat("repeat", 1, block);
        assertSame(argument, repeated.forward(argument));
        assertSame(argument, saveRepeat("branch-alias", repeated, state).build(true).model().orElseThrow().forward(argument));
    }

    @Test void whileUsesDynamicCarryReadonlyInvariantsAndModeSpecificStateIncludingZeroTrips() {
        Affine affine = affine(2, 1);
        Model body = Model.define(PrecisionPolicy.FLOAT64, List.of(VECTOR, SCALAR), affine.model().schema(),
                affine.model().stateInputs(), affine.model().initializations(),
                (values, state, mode) -> affine.model().forward(List.of(values.getFirst()), state, mode));
        Model model = Model.builder().input(VECTOR).input("limit", SCALAR)
                .whileLoop("loop", 1, values -> values.getFirst().sum().lessThan(values.get(1)), body, "limit").build();
        Tensor x = Tensor.input(VECTOR), limit = Tensor.input(SCALAR);
        ForwardResult forward = model.forward(List.of(x, limit), ForwardMode.TRAINING);
        Tensor first = forward.output().sum().backward().get(affine.weight());
        Tensor second = first.backward().get(affine.weight());
        List<Tensor> roots = List.of(forward.output(), update(model, forward, affine.offset()), first, second);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertValues(execution.compute(roots, bindings(model, List.of(x, limit), List.of(vector(1), scalar(8)))),
                    new double[][]{{8}, {3}, {5}, {2}});
            assertValues(execution.compute(roots, bindings(model, List.of(x, limit), List.of(vector(1), scalar(0)))),
                    new double[][]{{1}, {1}, {0}, {0}});
            assertArrayEquals(new double[]{15}, execution.compute(model.forward(List.of(x, limit)).getFirst(),
                    bindings(model, List.of(x, limit), List.of(vector(1), scalar(8)))).toDoubleArray());
            Affine other = affine(2, 0);
            Model otherBody = Model.define(PrecisionPolicy.FLOAT64, List.of(VECTOR, SCALAR), other.model().schema(),
                    other.model().stateInputs(), other.model().initializations(),
                    (values, state, mode) -> other.model().forward(List.of(values.getFirst()), state, mode));
            Model twoLoops = Model.builder().input(VECTOR).input("limit", SCALAR)
                    .whileLoop("first", 1, values -> values.getFirst().sum().lessThan(values.get(1)), body, "limit")
                    .whileLoop("second", 1, values -> values.getFirst().sum().lessThan(values.get(1)), otherBody, "limit").build();
            assertArrayEquals(new double[]{15}, execution.compute(twoLoops.forward(List.of(x, limit)).getFirst(),
                    bindings(twoLoops, List.of(x, limit), List.of(vector(1), scalar(8)))).toDoubleArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopenedAuthoredWhileThreadsStateOnlyInTraining(String backend) throws IOException {
        var offset = Tensor.input(SCALAR);
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var weight = Tensor.input(SCALAR);
        var offsetSlot = new StateEntry("offset", StateRole.BUFFER, SCALAR);
        var schema = new StateSchema(List.of(offsetSlot, new StateEntry("rng", StateRole.RNG, rng.descriptor()),
                new StateEntry("weight", StateRole.PARAMETER, SCALAR)));
        var inputs = List.of(SCALAR, SCALAR);
        var condition = Model.define(PrecisionPolicy.FLOAT64, inputs, new StateSchema(List.of(offsetSlot)),
                Map.of("offset", offset), (values, state, mode) ->
                        ForwardResult.of(values.getFirst().add(state.get("offset")).lessThan(values.getLast())));
        var body = Model.define(PrecisionPolicy.FLOAT64, inputs, schema, Map.of("offset", offset, "rng", rng, "weight", weight),
                (values, state, mode) -> {
                    var bias = state.get("offset");
                    var position = state.get("rng");
                    var next = values.getFirst().add(bias).add(position.select(0, 1).cast(DataType.FLOAT64)).add(state.get("weight"));
                    if (mode == ForwardMode.INFERENCE) return ForwardResult.of(next);
                    var successor = GraphRngState.fromTensor(position).uniform(SCALAR.shape(), DataType.FLOAT64).nextState();
                    return new ForwardResult(List.of(next), Map.of("offset", bias.add(number(1)), "rng", successor.tensor()));
                });
        var model = ControlFlow.whileLoop("accumulate", 1, condition, body);
        String rngName = name(model, rng);
        var initial = model.initialState(Map.of(name(model, offset), scalar(2).toByteArray(),
                rngName, HostValue.longs(Shape.of(2), 41, 7).toByteArray(), name(model, weight), scalar(1).toByteArray()));
        var path = directory.resolve("stateful-while.synmodel");
        var objective = new ModelPreparation.Objective(0, SCALAR, Tensor::mul, Map.of());
        Artifacts.save(path, ModelPreparation.training(model, initial, objective, Optional.empty(),
                new Sgd(.125), false, Optional.empty()));
        var artifact = Artifacts.load(path);
        assertEquals("While", ModelRevision.open(artifact).authoredSource().orElseThrow().structure().layer().kind());

        var noTrips = List.of(scalar(17.25), scalar(19.25));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var inference = execution.load(artifact).compileInference()) {
                assertArrayEquals(new double[]{17.25}, inference.run(noTrips).getFirst().toDoubleArray());
                assertValues(inference.run(List.of(scalar(0), scalar(30))), new double[][]{{30}});
                assertSameState(initial, inference.snapshot());
            }
            try (var training = execution.load(artifact).compileTraining()) {
                assertArrayEquals(new double[]{17.25}, training.run(List.of(noTrips.getFirst(), noTrips.getLast(), scalar(1))).toDoubleArray());
                assertSameState(initial, training.modelSnapshot());

                assertArrayEquals(new double[]{10}, training.run(List.of(scalar(0), scalar(13), scalar(1))).toDoubleArray());
                var oneTrip = training.modelSnapshot();
                assertState(oneTrip, model, offset, 3);
                assertState(oneTrip, model, weight, .875);
                assertArrayEquals(new long[]{41, 8}, HostValue.copyOf(rng.descriptor(), oneTrip.data(rngName)).toLongArray());

                assertArrayEquals(new double[]{25.75}, training.run(List.of(scalar(0), scalar(30), scalar(1))).toDoubleArray());
                var twoTrips = training.modelSnapshot();
                assertState(twoTrips, model, offset, 5);
                assertState(twoTrips, model, weight, .625);
                assertArrayEquals(new long[]{41, 10}, HostValue.copyOf(rng.descriptor(), twoTrips.data(rngName)).toLongArray());
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopensAnOperandEditInTheAuthoredWhileBody(String backend) throws IOException {
        var lessThan = pure(List.of(SCALAR, SCALAR), (values, state, mode) ->
                ForwardResult.of(values.getFirst().lessThan(values.getLast())));
        var condition = Model.builder().inputExact(SCALAR).input("limit", SCALAR)
                .named("probe").identity().then("compare", lessThan, "limit").build();
        var body = Model.builder().inputExact(SCALAR).input("limit", SCALAR)
                .then(value -> value.add(number(1))).named("pass").identity().build();
        var model = ControlFlow.whileLoop("step", 1, condition, body);
        var path = directory.resolve("original-while.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var artifact = Artifacts.load(path);
        var original = ModelRevision.open(artifact);
        var source = original.authoredSource().orElseThrow();
        var children = source.structure().children();
        var probe = children.getFirst().children().getFirst().anchor().orElseThrow();
        var pass = children.getLast().children().stream().filter(use -> use.layer().name().equals("step/body/pass"))
                .findFirst().orElseThrow();
        var passAnchor = pass.anchor().orElseThrow();
        var loopId = passAnchor.region().getFirst().enclosingNode();
        assertEquals(List.of(new ModelStructure.RegionStep(loopId, "condition")), probe.region());
        assertEquals(List.of(new ModelStructure.RegionStep(loopId, "body")), passAnchor.region());

        var loop = assertInstanceOf(GraphOperation.While.class, source.graph().node(loopId).operation());
        var invariant = new ModelStructure.Anchor(passAnchor.region(), loop.body().graph().inputs().get(1));
        var sibling = new ModelStructure.Anchor(probe.region(), loop.condition().graph().inputs().get(1));
        var useId = pass.useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> original.withOperand(useId, 0, sibling));

        var edited = directory.resolve("edited-while.synmodel");
        Artifacts.save(edited, original.withOperand(useId, 0, invariant).build(true).artifact());
        var editedArtifact = Artifacts.load(edited);
        var editedSource = ModelRevision.open(editedArtifact).authoredSource().orElseThrow();
        var editedLoop = assertInstanceOf(GraphOperation.While.class, editedSource.graph().node(loopId).operation());
        assertEquals(loop.condition(), editedLoop.condition());

        var values = List.of(scalar(3), scalar(6.5));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var inference = execution.load(artifact).compileInference()) {
                assertValues(inference.run(values), new double[][]{{7}});
            }
            try (var inference = execution.load(editedArtifact).compileInference()) {
                assertValues(inference.run(values), new double[][]{{6.5}});
            }
        }
    }

    @Test void scanKeepsTupleCarryAndSequenceCoordinatesForReverseNonleadingAndEmptyTime() {
        Tensor weight = Tensor.input(SCALAR), offset = Tensor.input(SCALAR);
        StateSchema schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, SCALAR),
                new StateEntry("offset", StateRole.BUFFER, SCALAR)));
        Model step = Model.define(PrecisionPolicy.FLOAT64, List.of(VECTOR, VECTOR, SCALAR), schema,
                Map.of("weight", weight, "offset", offset), initializers(.5, 1), (values, state, mode) -> {
                    Tensor next = values.get(0).add(values.get(1).mul(state.get("weight"))).add(state.get("offset"));
                    return new ForwardResult(List.of(next, next.mul(values.get(2))), mode == ForwardMode.TRAINING
                            ? Map.of("offset", state.get("offset").add(number(1))) : Map.of());
                });
        Tensor h = Tensor.input(VECTOR), sequence = Tensor.input(descriptor(1, 3)), gain = Tensor.input(SCALAR);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (boolean reverse : List.of(false, true)) {
                Model scan = ControlFlow.scan("scan", step, 1, List.of(sequence.descriptor()), -1, reverse);
                ForwardResult result = scan.forward(List.of(h, sequence, gain), ForwardMode.TRAINING);
                Tensor loss = result.outputs().get(0).sum().add(result.outputs().get(1).sum());
                Gradients gradients = loss.backward();
                Model projected = Model.builder().input(VECTOR).input("sequence", sequence.descriptor()).input("gain", SCALAR)
                        .scan("scan", step, 1, 1, -1, reverse, 1, "sequence", "gain").build();
                Tensor projectedOutput = projected.forward(List.of(h, sequence, gain), ForwardMode.TRAINING).output();
                double[] emissions = reverse ? new double[]{23, 15, 8} : new double[]{6, 13, 23};
                assertValues(execution.compute(List.of(result.outputs().get(0), result.outputs().get(1),
                                update(scan, result, offset), gradients.get(weight), gradients.get(sequence), projectedOutput),
                        bindings(scan, List.of(h, sequence, gain), List.of(vector(1), value(Shape.of(1, 3), 2, 3, 4), scalar(2)))),
                        new double[][]{{11.5}, emissions, {4}, {reverse ? 49 : 41},
                                reverse ? new double[]{1.5, 2.5, 3.5} : new double[]{3.5, 2.5, 1.5}, emissions});
            }
            Tensor empty = Tensor.input(descriptor(1, 0));
            Model scan = ControlFlow.scan("empty", step, 1, List.of(empty.descriptor()), 1, false);
            ForwardResult result = scan.forward(List.of(h, empty, gain), ForwardMode.TRAINING);
            assertValues(execution.compute(List.of(result.outputs().getFirst(), result.outputs().get(1), update(scan, result, offset),
                            result.outputs().getFirst().sum().backward().get(weight)),
                    bindings(scan, List.of(h, empty, gain), List.of(vector(1), value(Shape.of(1, 0)), scalar(2)))),
                    new double[][]{{1}, {}, {1}, {0}});
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopenedAuthoredReverseScanKeepsCoordinatesAndThreadsState(String backend) throws IOException {
        var lane = descriptor(2);
        var offset = Tensor.input(SCALAR);
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var schema = new StateSchema(List.of(new StateEntry("offset", StateRole.BUFFER, SCALAR),
                new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var step = Model.define(PrecisionPolicy.FLOAT64, List.of(lane, lane, SCALAR, lane), schema,
                Map.of("offset", offset, "rng", rng), (data, state, mode) -> {
                    var bias = state.get("offset");
                    var position = state.get("rng");
                    var next = data.getFirst().add(data.get(1)).add(bias).add(position.select(0, 1).cast(DataType.FLOAT64));
                    var outputs = List.of(next, next.mul(data.get(2)).add(data.getLast()));
                    if (mode == ForwardMode.INFERENCE) return ForwardResult.of(outputs);
                    var successor = GraphRngState.fromTensor(position).uniform(SCALAR.shape(), DataType.FLOAT64).nextState();
                    return new ForwardResult(outputs, Map.of("offset", bias.add(number(1)), "rng", successor.tensor()));
                });
        var initialOffset = scalar(2);
        var initialRng = HostValue.longs(Shape.of(2), 41, 7);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (int time : new int[]{3, 0}) {
                var sequence = descriptor(2, time);
                var model = ControlFlow.scan("reverse", step, 1, List.of(sequence), -1, true);
                var offsetName = name(model, offset);
                var rngName = name(model, rng);
                var initial = model.initialState(Map.of(offsetName, initialOffset.toByteArray(), rngName, initialRng.toByteArray()));
                var path = directory.resolve("reverse-" + time + ".synmodel");
                Artifacts.save(path, ModelPreparation.inference(model, initial));
                var artifact = Artifacts.load(path);
                assertSameState(initial, artifact.state());
                var revision = ModelRevision.open(artifact);
                var source = revision.authoredSource().orElseThrow();
                var graph = source.graph();
                var node = graph.nodes().stream().filter(n -> n.operation() instanceof GraphOperation.Scan).findFirst().orElseThrow();
                var scan = assertInstanceOf(GraphOperation.Scan.class, node.operation());
                assertTrue(scan.reverse());
                assertFalse(scan.lengthAware());
                assertEquals(3, scan.carryCount());
                assertEquals(1, scan.sequenceCount());
                assertEquals(3, scan.invariantCount());
                assertEquals(1, scan.emissionCount());
                assertEquals(List.of(lane, sequence, SCALAR, lane), source.structure().layer().inputs());
                assertEquals(List.of(lane, descriptor(time, 2)), source.structure().layer().outputs());
                var body = scan.body().graph();
                assertEquals(List.of(lane, SCALAR, rng.descriptor(), lane, SCALAR, lane, BOOL),
                        body.inputs().stream().map(id -> body.value(id).descriptor()).toList());
                assertFalse(scan.body().residuals().isEmpty());
                assertEquals(4 + scan.body().residuals().size(), node.outputs().size());

                var dataPorts = source.inputs().stream().map(port -> graph.inputs().get(port.graphInputIndex())).toList();
                var transpose = new AuthoredPorts(graph).producer(node.inputs().get(3));
                assertEquals(new GraphOperation.Primitive(new IndexOperation.Permute(List.of(1, 0))), transpose.operation());
                assertEquals(List.of(dataPorts.get(1)), transpose.inputs());
                assertEquals(dataPorts.getFirst(), node.inputs().getFirst());
                assertEquals(List.of(dataPorts.get(2), dataPorts.get(3), graph.inputs().get(source.modeInputIndex().orElseThrow())),
                        node.inputs().subList(4, 7));
                var computation = source.computation();
                assertEquals(schema.entries().stream().map(StateEntry::role).toList(),
                        computation.schema().entries().stream().map(StateEntry::role).toList());
                for (int i = 0; i < computation.bindings().size(); i++) {
                    var binding = computation.bindings().get(i);
                    assertEquals(graph.inputs().get(binding.inputIndex()), node.inputs().get(i + 1));
                    assertEquals(node.outputs().get(i + 1),
                            computation.graph().forwardOutputs().get(binding.updateIndex().orElseThrow()));
                }

                boolean empty = time == 0;
                var inputs = List.of(value(lane.shape(), 1, 10),
                        empty ? value(sequence.shape()) : value(sequence.shape(), 2, 3, 4, 20, 30, 40),
                        scalar(2), value(lane.shape(), 100, 1000));
                double[][] zero = {{1, 10}, {}};
                assertReopenedForward(Execution.on(runtime), revision, inputs,
                        empty ? zero : new double[][]{{37, 127}, {174, 1254, 152, 1196, 128, 1118}},
                        empty ? zero : new double[][]{{43, 133}, {186, 1266, 156, 1200, 128, 1118}},
                        Map.of(offsetName, empty ? initialOffset : scalar(5),
                                rngName, empty ? initialRng : HostValue.longs(Shape.of(2), 41, 10)));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopensAndImportsAnEditedScanWithDormantStepHistory(String backend) throws IOException {
        var lane = descriptor(2);
        var sequence = descriptor(2, 3);
        var step = Model.builder().inputExact(lane).input("replacement", lane)
                .named("first").identity().named("pass").identity().build();
        var model = Model.builder().inputExact(sequence).input("replacement", lane)
                .scan("map", step, 0, 1, -1, true, 0, "replacement").build();
        var path = directory.resolve("original-scan.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var artifact = Artifacts.load(path);
        var original = ModelRevision.open(artifact);
        var source = original.authoredSource().orElseThrow();
        assertEquals("replacement", source.inputs().getLast().name());
        var stepUses = source.structure().children().getFirst().children().getFirst().children();
        var first = stepUses.stream().filter(use -> use.layer().name().endsWith("/first")).findFirst().orElseThrow();
        var pass = stepUses.stream().filter(use -> use.layer().name().endsWith("/pass")).findFirst().orElseThrow();
        var replacement = stepUses.stream().filter(use -> use.layer().kind().equals("ScopeInput")
                && use.layer().name().endsWith("/input/1")).findFirst().orElseThrow();
        var firstId = first.useId().orElseThrow();
        var firstAnchor = first.anchor().orElseThrow();
        var passAnchor = pass.anchor().orElseThrow();
        var replacementAnchor = replacement.anchor().orElseThrow();
        var scanId = passAnchor.region().getFirst().enclosingNode();
        assertEquals(List.of(new ModelStructure.RegionStep(scanId, "body")), passAnchor.region());
        assertEquals(passAnchor.region(), firstAnchor.region());
        assertEquals(passAnchor.region(), replacementAnchor.region());
        assertEquals(List.of(lane), replacement.layer().inputs());
        assertEquals(List.of(lane), replacement.layer().outputs());
        var scan = assertInstanceOf(GraphOperation.Scan.class, source.graph().node(scanId).operation());
        var body = scan.body().graph();
        var ports = new AuthoredPorts(body);
        assertEquals(List.of(firstAnchor.result()), ports.producer(passAnchor.result()).inputs());
        var replacementAlias = ports.producer(replacementAnchor.result());
        assertInstanceOf(GraphOperation.Alias.class, replacementAlias.operation());
        assertEquals(List.of(body.inputs().get(1)), replacementAlias.inputs());
        assertEquals(lane, body.value(replacementAnchor.result()).descriptor());
        assertFalse(body.outputs().contains(replacementAnchor.result()));
        var histories = scan.body().residuals();
        assertEquals(List.of(firstAnchor.result(), passAnchor.result(), scan.body().results().getFirst()), histories);

        var edited = directory.resolve("edited-scan.synmodel");
        Artifacts.save(edited, original.withOperand(pass.useId().orElseThrow(), 0, replacementAnchor).build(true).artifact());
        var editedArtifact = Artifacts.load(edited);
        var reopened = ModelRevision.open(editedArtifact);
        var editedSource = reopened.authoredSource().orElseThrow();
        assertEquals(source.structure(), editedSource.structure());
        var editedScan = assertInstanceOf(GraphOperation.Scan.class, editedSource.graph().node(scanId).operation());
        assertEquals(histories, editedScan.body().residuals());
        var editedPorts = new AuthoredPorts(editedScan.body().graph());
        assertEquals(List.of(replacementAnchor.result()), editedPorts.producer(passAnchor.result()).inputs());

        var composed = Model.builder().inputExact(sequence).input("replacement", lane).named("outer").identity()
                .then("nested", reopened.build(true).model().orElseThrow(), "replacement").build();
        var composedSource = composed.source().orElseThrow();
        var composedPath = directory.resolve("composed-scan.synmodel");
        Artifacts.save(composedPath, ModelPreparation.inference(composed, composed.initialState()));
        var composedArtifact = Artifacts.load(composedPath);
        var imported = ModelRevision.open(composedArtifact).authoredSource().orElseThrow();
        assertEquals(composedSource.structure(), imported.structure());
        var importedScanUse = imported.structure().children().getLast().children().getFirst();
        var importedStep = importedScanUse.children().getFirst().children();
        var importedFirst = importedStep.stream().filter(use -> use.layer().name().endsWith("/first")).findFirst().orElseThrow();
        assertEquals("nested/map/step/first", importedFirst.layer().name());
        assertNotEquals(firstId, importedFirst.useId().orElseThrow());
        var importedFirstAnchor = importedFirst.anchor().orElseThrow();
        var importedPassAnchor = importedStep.stream().filter(use -> use.layer().name().endsWith("/pass"))
                .findFirst().orElseThrow().anchor().orElseThrow();
        var importedReplacement = importedStep.stream().filter(use -> use.layer().kind().equals("ScopeInput")
                && use.layer().name().equals("nested/" + replacement.layer().name())).findFirst().orElseThrow();
        var importedReplacementAnchor = importedReplacement.anchor().orElseThrow();
        var importedScanId = importedFirstAnchor.region().getFirst().enclosingNode();
        assertEquals(List.of(new ModelStructure.RegionStep(importedScanId, "body")), importedFirstAnchor.region());
        assertEquals(importedFirstAnchor.region(), importedPassAnchor.region());
        assertEquals(importedFirstAnchor.region(), importedReplacementAnchor.region());
        var importedScan = assertInstanceOf(GraphOperation.Scan.class, imported.graph().node(importedScanId).operation());
        var importedBody = importedScan.body();
        assertEquals(List.of(importedFirstAnchor.result(), importedPassAnchor.result(), importedBody.results().getFirst()),
                importedBody.residuals());
        var importedGraph = importedBody.graph();
        var importedPorts = new AuthoredPorts(importedGraph);
        assertEquals(List.of(importedPassAnchor.result()), importedPorts.producer(importedBody.results().getFirst()).inputs());
        var dormant = importedPorts.producer(importedFirstAnchor.result());
        assertInstanceOf(GraphOperation.Alias.class, dormant.operation());
        assertEquals(List.of(importedGraph.inputs().getFirst()), dormant.inputs());
        var importedReplacementAlias = importedPorts.producer(importedReplacementAnchor.result());
        assertInstanceOf(GraphOperation.Alias.class, importedReplacementAlias.operation());
        assertEquals(List.of(importedGraph.inputs().get(1)), importedReplacementAlias.inputs());
        assertEquals(lane, importedGraph.value(importedReplacementAnchor.result()).descriptor());
        assertEquals(List.of(importedReplacementAnchor.result()), importedPorts.producer(importedPassAnchor.result()).inputs());

        var values = List.of(value(sequence.shape(), 2, 3, 4, 20, 30, 40), value(lane.shape(), -2, -20));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var inference = execution.load(artifact).compileInference()) {
                assertArrayEquals(new double[]{2, 20, 3, 30, 4, 40}, inference.run(values).getFirst().toDoubleArray());
            }
            for (var revised : List.of(editedArtifact, composedArtifact)) {
                try (var inference = execution.load(revised).compileInference()) {
                    assertArrayEquals(new double[]{-2, -20, -2, -20, -2, -20}, inference.run(values).getFirst().toDoubleArray());
                }
            }
        }
    }

    @Test void scanThreadsBatchNormAndDropoutLikeExplicitSequentialApplication() throws Exception {
        Model step = normalization(17);
        Tensor x = Tensor.input(descriptor(3, 2, 1));
        Model model = Model.builder().input(x.descriptor()).scan("sequence", step).build();
        ForwardResult scan = model.forward(x, ForwardMode.TRAINING);
        Unrolled reference = unroll(step, x, 3);
        Tensor scale = stateEnding(step, "/scale");
        Tensor mean = stateEnding(step, "/runningMean"), variance = stateEnding(step, "/runningVariance");
        Tensor rng = stateEnding(step, "/rng");
        var roots = new ArrayList<>(List.of(scan.output(), reference.output(), scan.output().sum().backward().get(scale),
                reference.output().sum().backward().get(scale), scan.output().sum().backward().get(x),
                reference.output().sum().backward().get(x), update(model, scan, mean), update(model, scan, variance),
                update(model, scan, rng), reference.state().get(name(step, rng))));
        try (var runtime = XlaBackend.open()) {
            var values = Execution.on(runtime).compute(roots, bindings(model, List.of(x),
                    List.of(value(Shape.of(3, 2, 1), 1, 3, 3, 7, 2, 6))));
            for (int pair : new int[]{0, 2, 4}) assertArrayEquals(values.get(pair + 1).toDoubleArray(), values.get(pair).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{3.5}, values.get(6).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{6.375}, values.get(7).toDoubleArray(), 1e-12);
            assertArrayEquals(values.get(9).toLongArray(), values.get(8).toLongArray());
            assertEquals(6, values.get(8).toLongArray()[1]);
            assertTrue(model.forward(x, ForwardMode.INFERENCE).updates().isEmpty());
            HostValue input = value(Shape.of(3, 2, 1), 1, 3, 3, 7, 2, 6);
            try (var session = Execution.on(runtime).training(model)
                    .objective(SCALAR, (prediction, gain) -> prediction.sum().mul(gain)).optimizer(new Sgd(.01)).compile()) {
                session.run(List.of(input, scalar(1)));
                Path file = directory.resolve("stochastic-scan.synmodel");
                session.save(file);
                try (var restored = Execution.on(runtime).load(file).compileTraining()) {
                    assertArrayEquals(session.run(List.of(input, scalar(1))).toDoubleArray(),
                            restored.run(List.of(input, scalar(1))).toDoubleArray(), 1e-11);
                    assertEquals(12, HostValue.copyOf(rng.descriptor(),
                            restored.modelSnapshot().data(name(model, rng))).toLongArray()[1]);
                }
            }
        }
    }

    @Test void conditionalDoesNotAdvanceInactiveBatchNormOrRngAndInferenceDoesNotDropValues() {
        Model left = normalization(23), right = normalization(31);
        Model model = ControlFlow.conditional("gate", values -> values.getFirst().sum().greaterThan(number(0)), left, right);
        Tensor x = Tensor.input(left.inputDescriptor());
        ForwardResult forward = model.forward(x, ForwardMode.TRAINING);
        List<Tensor> roots = List.of(update(model, forward, stateEnding(left, "/rng")), update(model, forward, stateEnding(right, "/rng")),
                update(model, forward, stateEnding(left, "/runningMean")), update(model, forward, stateEnding(right, "/runningMean")));
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            var data = bindings(model, List.of(x), List.of(value(Shape.of(2, 1), 1, 3)));
            List<HostValue> result = execution.compute(roots, data);
            assertEquals(2, result.get(0).toLongArray()[1]);
            assertEquals(0, result.get(1).toLongArray()[1]);
            assertArrayEquals(new double[]{1}, result.get(2).toDoubleArray());
            assertArrayEquals(new double[]{0}, result.get(3).toDoubleArray());
            assertArrayEquals(new double[]{1 / Math.sqrt(2), 3 / Math.sqrt(2)},
                    execution.compute(model.forward(x), data).toDoubleArray(), 1e-12);
        }
    }

    @Test void randomDrawsInsideWhileInsideScanReplayTheSameMasksForGradients() {
        Tensor rng = Tensor.input(new TensorDescriptor(DataType.INT64, Shape.of(2)));
        TensorDescriptor vector = descriptor(2);
        StateSchema schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        Model sample = Model.define(PrecisionPolicy.FLOAT64, List.of(vector), schema, Map.of("rng", rng),
                Map.of("rng", new Model.Initialization(Initializers.rng(), 41)), (values, state, mode) -> {
                    if (mode == ForwardMode.INFERENCE) return ForwardResult.of(values.getFirst());
                    RandomResult uniform = GraphRngState.fromTensor(state.get("rng")).uniform(Shape.of(2), DataType.FLOAT64);
                    RandomResult normal = uniform.nextState().normal(Shape.of(2), DataType.FLOAT64);
                    DropoutResult dropout = values.getFirst().mul(uniform.output()).add(normal.output()).dropout(.5, normal.nextState());
                    return new ForwardResult(List.of(dropout.output()), Map.of("rng", dropout.nextState().tensor()));
                });
        Model body = Model.define(PrecisionPolicy.FLOAT64, List.of(vector, INTEGER), schema, sample.stateInputs(), sample.initializations(),
                (values, state, mode) -> {
                    ForwardResult result = sample.forward(List.of(values.getFirst()), state, mode);
                    return new ForwardResult(List.of(result.output(), values.get(1).add(Tensor.scalar(ScalarValue.int64(1)))), result.updates());
                });
        Model loop = ControlFlow.whileLoop("draws", 2,
                values -> values.get(1).lessThan(Tensor.scalar(ScalarValue.int64(2))), body);
        Model step = Model.builder().input(vector).input("counter", INTEGER).then("project", loop, 0, "counter").build();
        Model stepWithZero = Model.define(PrecisionPolicy.FLOAT64, List.of(vector), step.schema(), step.stateInputs(), step.initializations(),
                (values, state, mode) -> step.forward(List.of(values.getFirst(), Tensor.scalar(ScalarValue.int64(0))), state, mode));
        Tensor x = Tensor.input(descriptor(3, 2));
        Model model = ControlFlow.scan("scan", stepWithZero, 0, List.of(x.descriptor()), 0, false);
        ForwardResult scan = model.forward(x, ForwardMode.TRAINING);
        Model twice = ControlFlow.repeat("twice", 2, sample);
        Unrolled reference = unroll(twice, x, 3);
        try (var runtime = XlaBackend.open()) {
            List<HostValue> result = Execution.on(runtime).compute(List.of(scan.output(), reference.output(),
                            scan.output().sum().backward().get(x), reference.output().sum().backward().get(x),
                            update(model, scan, rng), reference.state().get(name(twice, rng))),
                    bindings(model, List.of(x), List.of(value(Shape.of(3, 2), 0, 1, 2, 3, 4, 5))));
            assertArrayEquals(result.get(1).toDoubleArray(), result.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(result.get(3).toDoubleArray(), result.get(2).toDoubleArray(), 1e-12);
            assertArrayEquals(result.get(5).toLongArray(), result.get(4).toLongArray());
            assertEquals(36, result.get(4).toLongArray()[1]);
        }
    }

    @Test void nestedScansAndRecurrentLayersKeepNativeValuesAndHigherGradients() {
        TensorDescriptor scalar = SCALAR;
        Model multiply = pure(List.of(scalar, scalar), (values, state, mode) -> {
            Tensor next = values.get(0).mul(values.get(1));
            return ForwardResult.of(List.of(next, next));
        });
        Model inner = ControlFlow.scan("inner", multiply, 1, List.of(descriptor(2)), 0, false);
        Model row = pure(List.of(descriptor(2)), (values, state, mode) ->
                ForwardResult.of(inner.forward(List.of(number(1), values.getFirst()), mode).outputs().get(1).sum()));
        Tensor x = Tensor.input(descriptor(2, 2));
        Model outer = ControlFlow.scan("outer", row, 0, List.of(x.descriptor()), 0, false);
        Tensor output = outer.forward(x);
        Tensor first = output.sum().backward().get(x), second = first.sum().backward().get(x);
        TensorDescriptor recurrentInput = descriptor(2, 1, 1);
        Tensor w = Tensor.input(descriptor(1, 1));
        Model recurrent = pure(List.of(recurrentInput, w.descriptor()), (values, state, mode) -> {
            Tensor sequence = values.getFirst(), weight = values.get(1);
            var result = RecurrentScan.rnn(sequence, Tensor.full(Shape.of(1), ScalarValue.int64(2)),
                    Tensor.full(Shape.of(1, 1), ScalarValue.float64(0)), weight,
                    Tensor.full(Shape.of(1, 1), ScalarValue.float64(0)), RecurrentDirection.FORWARD);
            return ForwardResult.of(result.finalHidden());
        });
        Tensor sequence = Tensor.input(descriptor(2, 2, 1, 1));
        Model recurrentOuter = ControlFlow.scan("rnn", recurrent, 0, List.of(sequence.descriptor()), 0, false);
        Tensor hidden = recurrentOuter.forward(List.of(sequence, w)).getFirst();
        Tensor gradient = hidden.sum().backward().get(w);
        Tensor curvature = gradient.sum().backward().get(w);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertValues(execution.compute(List.of(output, first, second), Map.of(x, value(Shape.of(2, 2), 2, 3, 4, 5))),
                    new double[][]{{8, 24}, {4, 2, 6, 4}, {1, 1, 1, 1}});
            double a = Math.tanh(.4), b = Math.tanh(.8);
            assertValues(execution.compute(List.of(hidden, gradient, curvature), Map.of(
                            sequence, value(Shape.of(2, 2, 1, 1), 1, 2, 3, 4), w, value(Shape.of(1, 1), .2))),
                    new double[][]{{a, b}, {2 * (1 - a * a) + 4 * (1 - b * b)},
                            {-8 * a * (1 - a * a) - 32 * b * (1 - b * b)}});
        }
    }

    @Test void savedTrainingResumesStateAndAppliesTheOptimizerOnceAfterSharedRepeatBackward() throws Exception {
        Affine block = affine(2, 1);
        Model model = Model.builder().input(VECTOR).repeat("stack", 3, block.model()).build();
        Path file = directory.resolve("control.synmodel");
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).training(model)
                     .objective(SCALAR, (prediction, gain) -> prediction.sum().mul(gain)).optimizer(new Sgd(.125)).compile()) {
            assertArrayEquals(new double[]{35}, session.run(List.of(vector(3), scalar(1))).toDoubleArray());
            assertState(session.modelSnapshot(), model, block.weight(), -3.25);
            assertState(session.modelSnapshot(), model, block.offset(), 4);
            session.save(file);
            try (var loaded = Execution.on(runtime).load(file).compileTraining()) {
                double expected = -70.984375;
                assertArrayEquals(new double[]{expected}, loaded.run(List.of(vector(3), scalar(1))).toDoubleArray());
                assertArrayEquals(new double[]{expected}, session.run(List.of(vector(3), scalar(1))).toDoubleArray());
                assertState(loaded.modelSnapshot(), model, block.weight(), -12.5078125);
                assertState(loaded.modelSnapshot(), model, block.offset(), 7);
            }
        }
    }

    @Test void immutableCapturedConstantsRemainReusableAcrossDistinctLexicalBodies() {
        Tensor constant = number(2);
        Model fixed = pure(List.of(VECTOR), (values, state, mode) -> ForwardResult.of(constant.reshape(1)));
        Model selected = ControlFlow.conditional("constant", values -> values.getFirst().sum().greaterThan(number(0)), fixed, fixed);
        Model body = pure(List.of(VECTOR), (values, state, mode) -> ForwardResult.of(values.getFirst().add(constant)));
        Model loop = ControlFlow.whileLoop("loop", 1, values -> values.getFirst().sum().lessThan(constant), body);
        Tensor x = Tensor.input(VECTOR);
        Tensor output = selected.forward(x), iterated = loop.forward(x);
        try (var runtime = XlaBackend.open()) {
            assertValues(Execution.on(runtime).compute(List.of(output, output.sum().backward().get(x),
                            iterated, iterated.sum().backward().get(x)), Map.of(x, vector(0))),
                    new double[][]{{2}, {0}, {2}, {1}});
        }
    }

    @Test void inferenceOnlyChildrenDoNotForceTrainingAdmissionForAnyControlBlock() {
        Model child = Model.builder().input(DataType.FLOAT64, 1, 1).batchNorm(1, .5, 1).build();
        Model conditional = ControlFlow.conditional("gate", values -> Tensor.scalar(ScalarValue.bool(true)), child, child);
        Model repeat = ControlFlow.repeat("repeat", 2, child);
        Model loop = ControlFlow.whileLoop("loop", 1, values -> Tensor.scalar(ScalarValue.bool(false)), child);
        Tensor x = Tensor.input(child.inputDescriptor()), sequence = Tensor.input(descriptor(2, 1, 1));
        Model scan = ControlFlow.scan("scan", child, 0, List.of(sequence.descriptor()), 0, false);
        for (Model model : List.of(conditional, repeat, loop))
            assertThrows(IllegalArgumentException.class, () -> model.forward(x, ForwardMode.TRAINING));
        assertThrows(IllegalArgumentException.class, () -> scan.forward(sequence, ForwardMode.TRAINING));
        try (var runtime = XlaBackend.open()) {
            assertValues(Execution.on(runtime).compute(List.of(conditional.forward(x), repeat.forward(x),
                            loop.forward(x), scan.forward(sequence)),
                    bindings(child, List.of(x, sequence), List.of(value(Shape.of(1, 1), 4), value(Shape.of(2, 1, 1), 4, 8)))),
                    new double[][]{{4 / Math.sqrt(2)}, {2}, {4}, {4 / Math.sqrt(2), 8 / Math.sqrt(2)}});
        }
    }

    private record Affine(Model model, Tensor weight, Tensor offset) {}
    private record Unrolled(Tensor output, Map<String, Tensor> state) {}

    private static Affine affine(double p, double b) {
        Tensor weight = Tensor.input(SCALAR), offset = Tensor.input(SCALAR);
        StateSchema schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, SCALAR),
                new StateEntry("offset", StateRole.BUFFER, SCALAR)));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(VECTOR), schema,
                Map.of("weight", weight, "offset", offset), initializers(p, b), (values, state, mode) ->
                        new ForwardResult(List.of(values.getFirst().mul(state.get("weight")).add(state.get("offset"))),
                                mode == ForwardMode.TRAINING ? Map.of("offset", state.get("offset").add(number(1))) : Map.of()));
        return new Affine(model, weight, offset);
    }

    private static Model conditionalStep(StateSchema schema, Map<String, Tensor> shared, boolean whenTrue) {
        return Model.define(PrecisionPolicy.FLOAT64, List.of(VECTOR, BOOL), schema, shared, (values, state, mode) -> {
            var data = values.getFirst();
            var offset = state.get("offset");
            var product = data.mul(state.get("weight"));
            var output = (whenTrue ? product : product.add(product)).add(offset);
            if (mode == ForwardMode.INFERENCE) return ForwardResult.of(output);

            var rng = GraphRngState.fromTensor(state.get("rng"));
            if (!whenTrue) rng = rng.uniform(Shape.of(2), DataType.FLOAT64).nextState();
            var next = rng.uniform(VECTOR.shape(), DataType.FLOAT64).nextState();
            return new ForwardResult(List.of(output), Map.of(
                    "offset", whenTrue ? offset.add(number(2)) : offset.sub(data.sum()), "rng", next.tensor()));
        });
    }

    private static Model identityBranch() {
        return Model.builder().inputExact(VECTOR).input("side", VECTOR).input("flag", BOOL).named("pass").identity().build();
    }

    private static Model tupleStep(double offset, long seed) {
        Tensor buffer = Tensor.input(SCALAR), rng = Tensor.input(DataType.INT64, Shape.of(2));
        var schema = new StateSchema(List.of(new StateEntry("offset", StateRole.BUFFER, SCALAR),
                new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        return Model.define(PrecisionPolicy.FLOAT64, List.of(VECTOR, VECTOR), schema,
                Map.of("offset", buffer, "rng", rng), Map.of(
                        "offset", new Model.Initialization(Initializers.constant(offset), 0),
                        "rng", new Model.Initialization(Initializers.rng(), seed)), (inputs, state, mode) -> {
                    var left = inputs.getFirst();
                    var bias = state.get("offset");
                    var first = inputs.getLast().add(bias);
                    var second = left.mul(number(2)).add(bias);
                    if (mode == ForwardMode.INFERENCE) return ForwardResult.of(List.of(first, second));

                    // Make the incoming RNG position observable in the tuple as well as in the final update.
                    var position = state.get("rng");
                    var next = GraphRngState.fromTensor(position).uniform(VECTOR.shape(), DataType.FLOAT64).nextState();
                    return new ForwardResult(List.of(first, second.add(position.select(0, 1).cast(DataType.FLOAT64))),
                            Map.of("offset", bias.add(left.sum()), "rng", next.tensor()));
                });
    }

    private ModelRevision saveRepeat(String fileName, Model model, StateSnapshot initial) throws IOException {
        Path path = directory.resolve(fileName + ".synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, initial));
        return ModelRevision.open(Artifacts.load(path));
    }

    private static Model.Source assertIterations(Model model, ModelRevision revision, String name, boolean shared) {
        var source = revision.authoredSource().orElseThrow();
        var repeat = source.structure();
        var original = model.source().orElseThrow().structure();
        assertEquals("Repeat", repeat.layer().kind());
        assertEquals(List.of(name + "/0/model", name + "/1/model"),
                repeat.children().stream().map(child -> child.layer().name()).toList());
        var ids = repeat.children().stream().map(child -> child.useId().orElseThrow()).toList();
        assertEquals(original.children().stream().map(child -> child.useId().orElseThrow()).toList(), ids);
        assertNotEquals(ids.getFirst(), ids.getLast());
        for (int i = 0; i < repeat.children().size(); i++) {
            var prefix = name + "/" + (shared ? 0 : i) + "/";
            assertEquals(Set.of(new ModelStructure.StateUse("offset", prefix + "offset"),
                            new ModelStructure.StateUse("rng", prefix + "rng")),
                    Set.copyOf(repeat.children().get(i).stateUses()));
        }
        return source;
    }

    private static void assertReopenedRepeat(String backend, ModelRevision revision, double[][] inference,
                                             double[][] training, Map<String, HostValue> expectedUpdates) {
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            assertReopenedForward(Execution.on(runtime), revision, List.of(vector(3), vector(11)), inference, training,
                    expectedUpdates);
        }
    }

    private static void assertReopenedForward(Execution execution, ModelRevision revision, List<HostValue> values,
                                               double[][] inference, double[][] training, Map<String, HostValue> expectedUpdates) {
        var reopened = revision.build(true);
        try (var session = execution.load(reopened.artifact()).compileInference()) {
            assertValues(session.run(values), inference);
        }

        var model = reopened.model().orElseThrow();
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var forward = model.forward(inputs, ForwardMode.TRAINING);
        assertEquals(expectedUpdates.keySet(), forward.updates().keySet());
        var roots = new ArrayList<>(forward.outputs());
        for (String name : expectedUpdates.keySet()) roots.add(forward.updates().get(name));
        var actual = execution.compute(roots, bindings(model, inputs, values));
        int outputCount = forward.outputs().size();
        assertValues(actual.subList(0, outputCount), training);
        for (var entry : expectedUpdates.entrySet())
            assertEquals(-1L, entry.getValue().data().mismatch(actual.get(outputCount++).data()), entry.getKey());
    }

    private static Map<String, Model.Initialization> initializers(double weight, double offset) {
        return Map.of("weight", new Model.Initialization(Initializers.constant(weight), 0),
                "offset", new Model.Initialization(Initializers.constant(offset), 0));
    }

    private static Model normalization(long seed) {
        return Model.builder().input(DataType.FLOAT64, 2, 1).seed(seed).batchNorm(1, .5, 1).dropout(.5).build();
    }

    private static Unrolled unroll(Model step, Tensor sequence, int count) {
        var state = new LinkedHashMap<>(step.stateInputs());
        var emitted = new ArrayList<Tensor>();
        for (int time = 0; time < count; time++) {
            Tensor value = sequence.slice(new long[]{time}, new long[]{time + 1}, new int[]{0}, new long[]{1}).squeeze(0);
            ForwardResult result = step.forward(List.of(value), state, ForwardMode.TRAINING);
            emitted.add(result.output());
            state.putAll(result.updates());
        }
        return new Unrolled(Tensor.stack(0, emitted.toArray(Tensor[]::new)), state);
    }

    private static Model pure(List<TensorDescriptor> inputs, Model.Definition definition) {
        return Model.define(PrecisionPolicy.FLOAT64, inputs, new StateSchema(List.of()), Map.of(), definition);
    }

    private static Tensor stateEnding(Model model, String suffix) {
        return model.stateInputs().entrySet().stream().filter(entry -> entry.getKey().endsWith(suffix)).findFirst().orElseThrow().getValue();
    }

    private static String name(Model model, Tensor leaf) {
        return model.stateInputs().entrySet().stream().filter(entry -> entry.getValue() == leaf).findFirst().orElseThrow().getKey();
    }

    private static Tensor update(Model model, ForwardResult result, Tensor leaf) { return result.updates().get(name(model, leaf)); }

    private static Map<Tensor, HostValue> bindings(Model model, List<Tensor> inputs, List<HostValue> values) {
        var result = new LinkedHashMap<Tensor, HostValue>();
        for (int i = 0; i < inputs.size(); i++) result.put(inputs.get(i), values.get(i));
        StateSnapshot snapshot = model.initialState();
        for (StateEntry entry : model.schema().entries())
            result.put(model.stateInputs().get(entry.name()), HostValue.copyOf(entry.descriptor(), snapshot.data(entry.name())));
        return result;
    }

    private static void assertState(StateSnapshot snapshot, Model model, Tensor leaf, double expected) {
        String name = name(model, leaf);
        assertArrayEquals(new double[]{expected}, HostValue.copyOf(snapshot.schema().entry(name).descriptor(), snapshot.data(name)).toDoubleArray());
    }

    private static void assertSameState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries())
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
    }

    private static void assertValues(List<HostValue> actual, double[][] expected) {
        assertEquals(expected.length, actual.size());
        for (int i = 0; i < expected.length; i++) assertArrayEquals(expected[i], actual.get(i).toDoubleArray(), 1e-11, "output " + i);
    }

    private static TensorDescriptor descriptor(long... dimensions) { return new TensorDescriptor(DataType.FLOAT64, Shape.of(dimensions)); }
    private static Tensor number(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static HostValue scalar(double value) { return HostValue.doubles(Shape.scalar(), value); }
    private static HostValue bool(boolean value) { return HostValue.copyOf(BOOL, new byte[]{(byte) (value ? 1 : 0)}); }
    private static HostValue vector(double value) { return value(Shape.of(1), value); }
    private static HostValue value(Shape shape, double... values) { return HostValue.doubles(shape, values); }
}
