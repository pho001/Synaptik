package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphBinding;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredGraphBindingTest {
    private static final Shape VECTOR = Shape.of(4);
    private static final Shape SCALAR = Shape.scalar();
    private static final String RNG = "dropout/rng";
    private static final HostValue START = HostValue.longs(Shape.of(2), 42, 7);
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void twoNamedAliasOutputsAndAStateUpdateShareOnePhysicalResult(String provider) throws IOException {
        var x = Tensor.input(DataType.FLOAT32, SCALAR);
        var descriptor = x.descriptor();
        var previous = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry("saved", StateRole.BUFFER, descriptor)));
        var input = new ValueId(0);
        var state = new ValueId(1);
        var first = new ValueId(2);
        var second = new ValueId(3);
        var graph = new Graph(List.of(new GraphValue(input, descriptor), new GraphValue(state, descriptor),
                new GraphValue(first, descriptor), new GraphValue(second, descriptor)),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.Alias(), List.of(input), List.of(first)),
                        new GraphNode(new NodeId(1), new GraphOperation.Alias(), List.of(input), List.of(second))),
                List.of(input, state), List.of(first, second));
        var source = new StatefulGraph(new CapturedGraph(graph, List.of(first, second, first), List.of()),
                schema, List.of(new StateBinding(1, OptionalInt.of(2))), 2);
        var bound = GraphBinding.bind(source, List.of(x, previous));
        var deployed = StateCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(List.of(x, previous)),
                schema, Map.of("saved", previous), Map.of());
        var transition = StateCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(List.of(x, previous)),
                schema, Map.of("saved", previous), bound.updates());
        var publications = transition.graph().forwardOutputs();
        assertEquals(List.of(publications.getFirst(), publications.getFirst(), publications.getFirst()), publications);
        assertEquals(2, transition.bindings().getFirst().updateIndex().orElseThrow());
        assertEquals(List.of(publications.getFirst()), transition.graph().graph().outputs());

        var initial = StateSnapshot.copyOf(schema, Map.of("saved", HostValue.floats(SCALAR, -1).data()));
        var names = List.of("second-name", "first-name");
        var step = new StatefulTraining.Step(transition, List.of("x"), names);
        var training = StatefulTraining.builder(schema).algorithm("store", Optional.empty(), Optional.of(step)).build();
        var program = new ModelProgram(deployed, Optional.empty(), Map.of())
                .withPortNames(List.of("x"), names).withStatefulTraining(training);
        Path file = directory.resolve("aliased-ports.synmodel");
        Artifacts.save(file, new ModelArtifact(program, initial));
        var opened = Artifacts.load(file);
        assertEquals(names, opened.program().portNames().orElseThrow().outputs());
        var storedStep = (StatefulTraining.Step) opened.program().statefulTraining().orElseThrow()
                .algorithms().getFirst().update().orElseThrow();
        assertEquals(names, storedStep.outputs());
        assertEquals(transition, storedStep.graph());
        var reopened = opened.program().inference().graph();
        var revised = ModelRevision.open(opened).build(true).artifact();
        assertEquals(names, revised.program().portNames().orElseThrow().outputs());
        assertEquals(reopened, revised.program().inference().graph());
        var inputValue = HostValue.floats(SCALAR, 23);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
             var session = Execution.on(runtime).load(revised).compileInference();
             var function = runtime.compile(StableHloLowering.lower(storedStep.graph(), ShapeBindings.empty(),
                     runtime.device().target(), TraceContext.disabled()));
             var before = runtime.uploadState(initial);
             var inputBuffer = runtime.upload(descriptor, inputValue.data());
             var result = function.execute(before, List.of(inputBuffer))) {
            var outputs = session.run(List.of(inputValue));
            assertEquals(2, outputs.size());
            assertArrayEquals(inputValue.toByteArray(), outputs.get(0).toByteArray());
            assertArrayEquals(inputValue.toByteArray(), outputs.get(1).toByteArray());
            assertEquals(2, result.outputs().size());
            for (var output : result.outputs()) assertArrayEquals(inputValue.toByteArray(), output.toHost());
            assertEquals(-1L, inputValue.data().mismatch(result.nextState().snapshot().data("saved")));
            assertEquals(-1L, initial.data("saved").mismatch(before.snapshot().data("saved")));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void boundDropoutUsesTheSelectedBranchAndItsMaskForBothConcatOrders(String provider) {
        var x = Tensor.input(DataType.FLOAT32, VECTOR);
        var ids = Tensor.input(DataType.INT64, VECTOR);
        var rng = Tensor.input(START.descriptor());
        var inputs = Map.of(x, HostValue.floats(VECTOR, 2, 3, 5, 7), ids, HostValue.longs(VECTOR, 3, 1, 0, 2), rng, START);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            for (boolean dropoutFirst : new boolean[]{false, true}) {
                for (double probability : new double[]{0, .5}) {
                    var source = dropout(dropoutFirst, probability);
                    for (boolean training : new boolean[]{false, true}) {
                        var bound = GraphBinding.bind(source, List.of(x, ids, Tensor.scalar(ScalarValue.bool(training)), rng));
                        var output = bound.outputs().get(0);
                        var gradient = output.sum().backward().get(x);
                        var next = bound.updates().get(RNG);
                        if (!training) assertSame(rng, next);
                        var values = execution.compute(List.of(output, bound.outputs().get(1), next, gradient), inputs);
                        boolean masked = training && probability != 0;
                        assertArrayEquals(!masked ? new float[]{7, 3, 2, 5, 7, 3, 2, 5}
                                : dropoutFirst ? new float[]{14, 0, 4, 0, 7, 3, 2, 5}
                                : new float[]{7, 3, 2, 5, 14, 0, 4, 0}, values.get(0).toFloatArray());
                        assertArrayEquals(masked ? new byte[]{1, 0, 1, 0} : new byte[]{1, 1, 1, 1}, values.get(1).toByteArray());
                        assertArrayEquals(HostValue.longs(Shape.of(2), 42, training ? 11 : 7).toByteArray(), values.get(2).toByteArray());
                        assertArrayEquals(masked ? new float[]{3, 1, 1, 3} : new float[]{2, 2, 2, 2}, values.get(3).toFloatArray());
                    }
                }
            }
        }
    }

    private static StatefulGraph dropout(boolean dropoutFirst, double probability) {
        var x = Tensor.input(DataType.FLOAT32, VECTOR);
        var ids = Tensor.input(DataType.INT64, VECTOR);
        var mode = Tensor.input(DataType.BOOL, SCALAR);
        var rng = Tensor.input(START.descriptor());
        var a = x.gather(ids, 0);
        var dataFormal = Tensor.input(a.descriptor());
        var rngFormal = Tensor.input(rng.descriptor());
        var arguments = List.of(dataFormal, rngFormal);
        var fixed = new TensorProducer(new StructuredOperation.Dropout(probability), arguments).outputs();
        var infData = Tensor.input(a.descriptor());
        var infRng = Tensor.input(rng.descriptor());
        var dropout = If.apply(mode, List.of(a, rng), FunctionBody.recomputing(arguments, fixed),
                FunctionBody.recomputing(List.of(infData, infRng),
                        List.of(infData, Tensor.full(VECTOR, ScalarValue.bool(true)), infRng)));
        var b = dropout.getFirst();
        var result = dropoutFirst ? Tensor.concat(0, b, a) : Tensor.concat(0, a, b);
        var schema = new StateSchema(List.of(new StateEntry(RNG, StateRole.RNG, rng.descriptor())));
        return StateCapture.capture(CaptureRequest.forward(List.of(result, dropout.get(1))).withInputs(List.of(x, ids, mode, rng)),
                schema, Map.of(RNG, rng), Map.of(RNG, dropout.get(2)));
    }
}
