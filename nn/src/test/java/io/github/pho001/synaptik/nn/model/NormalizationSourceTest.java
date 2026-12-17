package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.ir.GraphDependencies;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class NormalizationSourceTest {
    private static final Shape INPUT = Shape.of(2, 60);
    private static final Shape ACTIVATION = Shape.of(2, 6, 2, 5);
    private static final Shape TRAILING = Shape.of(2, 5);
    private static final float EPSILON = .03125f;
    private static final float MOMENTUM = .375f;
    private static final ScalarValue EPSILON_F32 = ScalarValue.float32(EPSILON);
    private static final String SCALE = "scale";
    private static final String BIAS = "bias";
    private static final String MEAN = "runningMean";
    private static final String VARIANCE = "runningVariance";

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void suffixNormalizationBindsItsExactDomainAndAffineOperands(boolean rms) {
        var builder = builder(PrecisionPolicy.BFLOAT16, DataType.FLOAT32);
        var source = scope(rms ? builder.rmsNorm(TRAILING, EPSILON) : builder.layerNorm(TRAILING, EPSILON),
                rms ? "RMSNorm" : "LayerNorm", DataType.FLOAT32, DataType.FLOAT32);
        var roles = rms ? List.of(SCALE) : List.of(SCALE, BIAS);
        var affine = state(source, DataType.BFLOAT16, TRAILING, roles, List.of());
        var expected = rms ? new NeuralOperation.AffineRmsNorm(TRAILING, EPSILON_F32)
                : new NeuralOperation.AffineLayerNorm(TRAILING, EPSILON_F32);
        var operation = source.ports().producer(throughAliases(source.ports(), source.result()));
        assertEquals(new GraphOperation.Primitive(expected), operation.operation());
        var inputs = new ArrayList<>(List.of(source.inlet()));
        inputs.addAll(affine);
        assertOperands(source.ports(), operation, inputs);
        assertStateless(source);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void channelNormalizationUsesSpatialStatisticsAndTheExactChannelAffineState(boolean grouped) {
        var builder = builder(PrecisionPolicy.BFLOAT16, DataType.FLOAT32);
        var source = scope(grouped ? builder.groupNorm(3, EPSILON) : builder.instanceNorm(EPSILON),
                grouped ? "GroupNorm" : "InstanceNorm", DataType.FLOAT32, DataType.FLOAT32);
        var affine = state(source, DataType.BFLOAT16, Shape.of(6), List.of(SCALE, BIAS), List.of());
        assertEquals("1", source.use().attributes().get("channelAxis"));
        if (grouped) assertEquals("3", source.use().attributes().get("groups"));
        assertEquals(Double.toString(EPSILON), source.use().attributes().get("epsilon"));

        var graph = source.source().graph();
        var published = GraphDependencies.from(graph, List.of(source.result()));
        var mean = new GraphOperation.Primitive(new ReductionOperation.Mean(List.of(2, 3), true));
        var domain = descriptor(DataType.FLOAT32, grouped ? Shape.of(2, 3, 2, 10) : ACTIVATION);
        assertTrue(graph.nodes().stream().anyMatch(node -> published.includes(node.id())
                && node.operation().equals(mean)
                && graph.value(node.inputs().getFirst()).descriptor().equals(domain)
                && GraphDependencies.from(graph, node.inputs()).uses(source.inlet())),
                "Published result must use the scoped activation's spatial statistics");
        var add = source.ports().producer(throughAliases(source.ports(), source.result()));
        assertEquals(new GraphOperation.Primitive(new Operation.Add()), add.operation());
        var bias = add.inputs().stream().filter(input -> GraphDependencies.from(graph, List.of(input))
                .uses(affine.getLast())).findFirst().orElseThrow();
        var normalized = add.inputs().stream().filter(input -> !input.equals(bias)).findFirst().orElseThrow();
        var normalizedInputs = GraphDependencies.from(graph, List.of(normalized));
        assertTrue(normalizedInputs.uses(source.inlet()));
        assertTrue(normalizedInputs.uses(affine.getFirst()));
        assertFalse(normalizedInputs.uses(affine.getLast()));
        assertFalse(GraphDependencies.from(graph, List.of(bias)).uses(affine.getFirst()));
        assertStateless(source);
    }

    @ParameterizedTest
    @EnumSource(value = PrecisionPolicy.class, names = {"BFLOAT16", "MIXED_BFLOAT16"})
    void batchNormalizationPublishesActivationAndEachStatisticFromTheCorrectModeResult(PrecisionPolicy policy) {
        // Exercise both FP32 activations with BF16 state and BF16 activations with FP32 master state.
        var inputType = policy == PrecisionPolicy.BFLOAT16 ? DataType.FLOAT32 : DataType.BFLOAT16;
        var source = scope(builder(policy, inputType).batchNorm(-1, MOMENTUM, EPSILON),
                "BatchNorm", inputType, DataType.FLOAT32);
        var statsType = policy.parameterType();
        var statsShape = Shape.of(5);
        var states = state(source, statsType, statsShape, List.of(SCALE, BIAS), List.of(MEAN, VARIANCE));
        assertEquals("3", source.use().attributes().get("channelAxis"));
        assertEquals(Double.toString(EPSILON), source.use().attributes().get("epsilon"));
        assertEquals(Double.toString(MOMENTUM), source.use().attributes().get("momentum"));
        var graph = source.source().graph();
        var producer = source.ports().producer(throughAliases(source.ports(), source.result()));
        var branch = assertInstanceOf(GraphOperation.If.class, producer.operation());
        var mode = graph.inputs().get(source.source().modeInputIndex().orElseThrow());
        assertEquals(descriptor(DataType.BOOL, Shape.scalar()), graph.value(mode).descriptor());
        assertEquals(mode, producer.inputs().getFirst());
        var outer = new ArrayList<>(List.of(source.inlet()));
        outer.addAll(states);
        var branchOperands = producer.inputs().subList(1, producer.inputs().size());
        assertEquals(outer.size(), branchOperands.size());
        var formals = outer.stream().map(operand -> {
            for (int i = 0; i < branchOperands.size(); i++) {
                if (underCasts(source.ports(), branchOperands.get(i)).equals(operand)) return i;
            }
            throw new AssertionError("Conditional does not bind scoped operand " + operand);
        }).toList();

        var training = new NeuralOperation.BatchNormTraining(3, ScalarValue.float32(MOMENTUM), EPSILON_F32);
        var inference = new NeuralOperation.BatchNormInference(3, EPSILON_F32);
        assertMode(branch.whenTrue(), formals, training, true, statsType, statsShape);
        assertMode(branch.whenFalse(), formals, inference, false, statsType, statsShape);

        var computation = source.source().computation();
        assertEquals(1, computation.forwardOutputCount());
        var outputs = computation.graph().forwardOutputs();
        assertEquals(3, outputs.size());
        assertEquals(producer.outputs().getFirst(), throughAliases(source.ports(), outputs.getFirst()));
        assertUpdate(source, producer, MEAN, 1, statsType, statsShape);
        assertUpdate(source, producer, VARIANCE, 2, statsType, statsShape);
    }

    private static ModelBuilder builder(PrecisionPolicy policy, DataType type) {
        return Model.builder().precision(policy).inputExact(descriptor(type, INPUT))
                .named("reshape").reshape(ACTIVATION).named("norm");
    }

    private record Scope(Model.Source source, ModelStructure use, AuthoredPorts ports, ValueId inlet, ValueId result) {}

    private static Scope scope(ModelBuilder builder, String kind, DataType inputType, DataType resultType) {
        var model = builder.build();
        var source = model.source().orElseThrow();
        var graph = source.graph();
        var ports = new AuthoredPorts(graph);
        var reshape = source.structure().children().getFirst();
        var norm = source.structure().children().getLast();
        assertEquals("norm", norm.layer().name());
        assertEquals(kind, norm.layer().kind());
        assertNotEquals(reshape.useId().orElseThrow(), norm.useId().orElseThrow());
        assertEquals(List.of(), reshape.stateUses());
        var logicalInput = reshape.anchor().orElseThrow().result();
        assertEquals(List.of(logicalInput), ports.inputs(norm));
        var inlets = norm.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).toList();
        assertEquals(1, inlets.size());
        var inlet = inlets.getFirst().anchor().orElseThrow();
        var anchor = norm.anchor().orElseThrow();
        assertEquals(List.of(), anchor.region());
        assertEquals(anchor.region(), inlet.region());
        var inletNode = ports.producer(inlet.result());
        assertInstanceOf(GraphOperation.Alias.class, inletNode.operation());
        assertEquals(List.of(logicalInput), inletNode.inputs());
        var declared = graph.inputs().get(source.inputs().getFirst().graphInputIndex());
        assertEquals(descriptor(inputType, INPUT), graph.value(declared).descriptor());
        assertTrue(GraphDependencies.from(graph, List.of(logicalInput)).uses(declared));
        var activation = descriptor(inputType, ACTIVATION);
        assertEquals(activation, graph.value(inlet.result()).descriptor());
        assertEquals(List.of(activation), norm.layer().inputs());
        var output = descriptor(resultType, ACTIVATION);
        assertEquals(output, graph.value(anchor.result()).descriptor());
        assertEquals(List.of(output), norm.layer().outputs());
        assertEquals(output, model.outputDescriptor());
        assertEquals(anchor.result(), source.computation().graph().forwardOutputs().getFirst());
        return new Scope(source, norm, ports, inlet.result(), anchor.result());
    }

    private static List<ValueId> state(Scope scope, DataType type, Shape shape,
                                       List<String> parameters, List<String> buffers) {
        var roles = new ArrayList<>(parameters);
        roles.addAll(buffers);
        var expectedUses = roles.stream().map(role -> new ModelStructure.StateUse(role, slot(role))).toList();
        assertEquals(expectedUses.size(), scope.use().stateUses().size());
        assertEquals(Set.copyOf(expectedUses), Set.copyOf(scope.use().stateUses()));
        var source = scope.source();
        assertEquals(Set.copyOf(roles.stream().map(NormalizationSourceTest::slot).toList()), source.stateSlots().keySet());
        var owner = source.stateSlots().get(slot(SCALE)).ownerId();
        var graph = source.graph();
        return roles.stream().map(role -> {
            var parameter = parameters.contains(role);
            var binding = binding(source, role);
            var descriptor = descriptor(type, shape);
            assertEquals(new StateEntry(slot(role), parameter ? StateRole.PARAMETER : StateRole.BUFFER, descriptor),
                    source.computation().schema().entry(slot(role)));
            var stateSlot = source.stateSlots().get(slot(role));
            assertEquals(owner, stateSlot.ownerId());
            assertEquals(role, stateSlot.localName());
            assertEquals(parameter, stateSlot.trainable());
            assertEquals(!parameter, binding.updateIndex().isPresent());
            var input = graph.inputs().get(binding.inputIndex());
            assertEquals(descriptor, graph.value(input).descriptor());
            return input;
        }).toList();
    }

    private static void assertStateless(Scope scope) {
        assertTrue(scope.source().modeInputIndex().isEmpty());
        assertEquals(List.of(scope.result()), scope.source().computation().graph().forwardOutputs());
    }

    private static void assertMode(GraphRegion region, List<Integer> formals, NeuralOperation expected,
                                   boolean training, DataType statsType, Shape statsShape) {
        var graph = region.graph();
        var ports = new AuthoredPorts(graph);
        assertEquals(3, region.results().size());
        var operation = ports.producer(throughAliases(ports, region.results().getFirst()));
        assertEquals(new GraphOperation.Primitive(expected), operation.operation());
        var inputs = formals.stream().map(graph.inputs()::get).toList();
        assertOperands(ports, operation, inputs);
        for (int slot = 1; slot <= 2; slot++) {
            var result = region.results().get(slot);
            assertEquals(descriptor(statsType, statsShape), graph.value(result).descriptor());
            if (training) {
                assertEquals(operation.outputs().get(slot), underCasts(ports, result));
                if (statsType != DataType.FLOAT32) {
                    var cast = ports.producer(throughAliases(ports, result));
                    assertEquals(new GraphOperation.Primitive(new Operation.Cast(statsType)), cast.operation());
                }
            } else {
                assertEquals(inputs.get(slot + 2), throughAliases(ports, result));
            }
        }
    }

    private static void assertUpdate(Scope scope, GraphNode branch, String role, int resultIndex,
                                     DataType statsType, Shape statsShape) {
        var source = scope.source();
        int publication = binding(source, role).updateIndex().orElseThrow();
        var result = source.computation().graph().forwardOutputs().get(publication);
        assertEquals(branch.outputs().get(resultIndex), throughAliases(scope.ports(), result));
        assertEquals(descriptor(statsType, statsShape), source.graph().value(result).descriptor());
    }

    private static void assertOperands(AuthoredPorts ports, GraphNode operation, List<ValueId> expected) {
        assertEquals(expected, operation.inputs().stream().map(input -> underCasts(ports, input)).toList());
    }

    private static ValueId throughAliases(AuthoredPorts ports, ValueId value) {
        for (GraphNode node; (node = ports.producer(value)) != null && node.operation() instanceof GraphOperation.Alias;) {
            value = node.inputs().getFirst();
        }
        return value;
    }

    private static ValueId underCasts(AuthoredPorts ports, ValueId value) {
        while (true) {
            var node = ports.producer(value);
            if (node == null || !(node.operation() instanceof GraphOperation.Primitive primitive
                    && primitive.operation() instanceof Operation.Cast)) return value;
            value = node.inputs().getFirst();
        }
    }

    private static StateBinding binding(Model.Source source, String role) {
        var entries = source.computation().schema().entries();
        for (int i = 0; i < entries.size(); i++) {
            if (entries.get(i).name().equals(slot(role))) return source.computation().bindings().get(i);
        }
        throw new AssertionError("Missing state binding for " + role);
    }

    private static String slot(String role) {
        return "norm/" + role;
    }

    private static TensorDescriptor descriptor(DataType type, Shape shape) {
        return new TensorDescriptor(type, shape);
    }
}
