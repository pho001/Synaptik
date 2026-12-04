package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxRuntimeLoopGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final OnnxTensor NUM = OnnxTensor.FLOAT64;
    private static final OnnxTensor INDEX = OnnxTensor.INT64;
    private static final OnnxTensor BOOL = OnnxTensor.BOOL;
    private static final Shape SCALAR = Shape.scalar(), PAIR = Shape.of(2);
    @TempDir Path directory;

    @Test void jointlyDifferentiatesGrowingCarriesAndHistoriesInTheReplacementPoint() throws Exception {
        var body = GraphProto.newBuilder().setName("grow_step")
                .addInput(port("i", INDEX, SCALAR)).addInput(port("active", BOOL, SCALAR))
                .addInput(variableVector("state"))
                .addNode(node("Mul", "scaled", "state", "scale"))
                .addNode(node("Concat", "next", "scaled", "x").addAttribute(integer("axis", 0)))
                .addNode(node("ReduceSum", "emission", "next").addAttribute(integer("keepdims", 0)))
                .addNode(node("Less", "again", "i", "cutoff"))
                .addOutput(port("again", BOOL, SCALAR)).addOutput(variableVector("next")).addOutput(port("emission", NUM, SCALAR));
        var graph = GraphProto.newBuilder().setName("growing_loop_gradient")
                .addInput(port("x", NUM, PAIR)).addInput(port("new_x", NUM, PAIR))
                .addInput(port("scale", NUM, SCALAR)).addInput(port("new_scale", NUM, SCALAR))
                .addInput(port("limit", INDEX, SCALAR)).addInput(port("cutoff", INDEX, SCALAR))
                .addInitializer(tensor("true", BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Loop", "last", "limit", "true", "x").addOutput("history").addAttribute(region("body", body)))
                .addNode(node("ReduceSum", "last_sum", "last").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "history_sum", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "loss", "last_sum", "history_sum"))
                .addNode(gradient("loss", List.of("x", "scale"), List.of("limit", "cutoff"), List.of("dx", "ds"),
                        "new_x", "new_scale", "limit", "cutoff"))
                .addOutput(port("dx", NUM, PAIR)).addOutput(port("ds", NUM, SCALAR));
        bothCpus(graph, run -> {
            checkGrowing(run, 4, 1, 17, 55); // Early stop after two steps.
            checkGrowing(run, 4, 0, 6, 10);
            checkGrowing(run, 0, 8, 1, 0);
        });
    }

    @Test void jacobianFollowsTheChangingRankOfTheSelectedBranch() throws Exception {
        var yes = GraphProto.newBuilder().setName("increase_rank")
                .addNode(node("Mul", "twice", "state", "two"))
                .addNode(node("Unsqueeze", "expanded", "twice", "axis"))
                .addOutput(unranked("expanded", NUM));
        var no = GraphProto.newBuilder().setName("keep_rank")
                .addNode(node("Neg", "negative", "state")).addOutput(unranked("negative", NUM));
        var body = GraphProto.newBuilder().setName("rank_step")
                .addInput(port("i", INDEX, SCALAR)).addInput(port("active", BOOL, SCALAR)).addInput(unranked("state", NUM))
                .addInitializer(tensor("axis", INDEX, Shape.of(1)).addInt64Data(0))
                .addInitializer(tensor("two", NUM, SCALAR).addDoubleData(2))
                .addNode(node("If", "next", "active").addAttribute(region("then_branch", yes)).addAttribute(region("else_branch", no)))
                .addNode(node("Not", "again", "active"))
                .addOutput(port("again", BOOL, SCALAR)).addOutput(unranked("next", NUM));
        var graph = GraphProto.newBuilder().setName("rank_changing_loop_gradient")
                .addInput(port("x", NUM, PAIR)).addInput(port("point", NUM, PAIR)).addInput(port("steps", INDEX, SCALAR))
                .addNode(node("Loop", "last", "steps", "", "x").addAttribute(region("body", body)))
                .addNode(gradient("last", List.of("x"), List.of("steps"), List.of("jacobian"), "point", "steps"))
                .addOutput(unranked("jacobian", NUM));
        bothCpus(graph, run -> {
            checkJacobian(run, 0, Shape.of(2, 2), 1);
            checkJacobian(run, 3, Shape.of(1, 1, 2, 2), -4);
            checkJacobian(run, 2, Shape.of(1, 2, 2), -2);
        }, false);
        // A standard ONNX public output has a declared rank; the carried state still changes its rank.
        var portable = graph.clone().clearNode().clearOutput().addNode(graph.getNode(0))
                .addInitializer(tensor("flat_shape", INDEX, Shape.of(1)).addInt64Data(2))
                .addNode(node("Reshape", "flat", "last", "flat_shape"))
                .addNode(gradient("flat", List.of("x"), List.of("steps"), List.of("jacobian"), "point", "steps"))
                .addOutput(port("jacobian", NUM, Shape.of(2, 2)));
        bothCpus(portable, run -> {
            checkJacobian(run, 0, Shape.of(2, 2), 1);
            checkJacobian(run, 3, Shape.of(2, 2), -4);
            checkJacobian(run, 2, Shape.of(2, 2), -2);
        });
    }

    @Test void gradientSpecializesADenseConditionalAtTheReplacementWidth() throws Exception {
        var thenBranch = GraphProto.newBuilder().setName("square")
                .addNode(node("Mul", "squared", "x", "x")).addOutput(unranked("squared", NUM));
        var elseBranch = GraphProto.newBuilder().setName("negate")
                .addNode(node("Neg", "negative", "x")).addOutput(unranked("negative", NUM));
        var replacement = Shape.of(3);
        var graph = GraphProto.newBuilder().setName("conditional_replacement_width")
                .addInput(variableVector("x")).addInput(port("point", NUM, replacement))
                .addInput(port("choose", BOOL, SCALAR)).addInput(port("alternate", BOOL, SCALAR))
                .addNode(node("If", "selected", "choose")
                        .addAttribute(region("then_branch", thenBranch)).addAttribute(region("else_branch", elseBranch)))
                .addNode(node("Flatten", "flat", "selected").addAttribute(integer("axis", 0)))
                .addNode(node("ReduceSum", "loss", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("choose"), List.of("dx"), "point", "alternate"))
                .addOutput(port("loss", NUM, SCALAR)).addOutput(port("dx", NUM, replacement));
        var descriptor = BOOL.descriptor(SCALAR);
        bothCpus(graph, run -> {
            for (byte alternate : new byte[]{0, 1}) {
                var results = run.execute(HostValue.doubles(PAIR, 2, 4), HostValue.doubles(replacement, 1, -2, 3),
                        HostValue.copyOf(descriptor, new byte[]{1}), HostValue.copyOf(descriptor, new byte[]{alternate}));
                assertArrayEquals(new double[]{20}, results.getFirst().toDoubleArray());
                assertArrayEquals(alternate == 0 ? new double[]{-1, -1, -1} : new double[]{2, -4, 6},
                        results.getLast().toDoubleArray());
            }
        });
    }

    @Test void countsActualEarlyTerminationWithoutAnEmissionOrATripLimit() throws Exception {
        var body = GraphProto.newBuilder().setName("grow_until_full")
                .addInput(port("i", INDEX, SCALAR)).addInput(port("active", BOOL, SCALAR)).addInput(variableVector("state"))
                .addInitializer(tensor("two", NUM, SCALAR).addDoubleData(2))
                .addNode(node("Mul", "scaled", "state", "two"))
                .addNode(node("Concat", "next", "scaled", "x").addAttribute(integer("axis", 0)))
                .addNode(node("Size", "size", "next")).addNode(node("Less", "again", "size", "capacity"))
                .addOutput(port("again", BOOL, SCALAR)).addOutput(variableVector("next"));
        var graph = GraphProto.newBuilder().setName("unbounded_growing_loop_gradient")
                .addInput(port("x", NUM, PAIR)).addInput(port("point", NUM, PAIR))
                .addInput(port("go", BOOL, SCALAR)).addInput(port("capacity", INDEX, SCALAR))
                .addNode(node("Loop", "last", "", "go", "x").addAttribute(region("body", body)))
                .addNode(node("ReduceSum", "loss", "last").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("go", "capacity"), List.of("dx"), "point", "go", "capacity"))
                .addOutput(port("dx", NUM, PAIR));
        bothCpus(graph, run -> {
            checkUntilFull(run, false, 6, 1);
            checkUntilFull(run, true, 6, 7);
            checkUntilFull(run, true, 4, 3);
        });
    }

    private static void checkUntilFull(Run run, boolean go, int capacity, double derivative) {
        var active = HostValue.copyOf(BOOL.descriptor(SCALAR), new byte[]{(byte) (go ? 1 : 0)});
        var result = run.execute(HostValue.doubles(PAIR, 13, 7), HostValue.doubles(PAIR, 5, 17),
                active, HostValue.longs(SCALAR, capacity)).getFirst();
        assertArrayEquals(new double[]{derivative, derivative}, result.toDoubleArray());
    }

    @Test void exportsRaggedRuntimeTapeAsStandardSequenceCarries() throws Exception {
        var width = Shape.ofDimensions(OnnxValueTypes.unknown());
        var count = Tensor.input(DataType.INT64, SCALAR);
        var input = Tensor.input(DataType.FLOAT32, width);
        var enabled = Tensor.input(DataType.BOOL, SCALAR);
        var iteration = Tensor.input(count.descriptor());
        var active = Tensor.input(enabled.descriptor());
        var carry = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(OnnxValueTypes.unknown()));
        var mode = Tensor.input(enabled.descriptor());
        var draw = RandomOps.dropoutWithMode(carry, Tensor.scalar(ScalarValue.float32(.5f)), mode,
                GraphRngState.initial(19, 0), Optional.empty());
        var next = Tensor.concat(0, draw.output(), Tensor.full(Shape.of(1), ScalarValue.float32(1)));
        var body = FunctionBody.recomputing(List.of(iteration, active, carry, mode), List.of(active, next));
        var primal = RuntimeControlOps.loop(count, Tensor.scalar(ScalarValue.bool(true)),
                List.of(input), List.of(enabled), body, true, false).getFirst();
        var jacobian = Autograd.jacobian(primal, List.of(input), Set.of()).getFirst();
        var vjp = Autograd.vjp(primal, primal).get(input);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(primal, jacobian, vjp)).withInputs(List.of(count, input, enabled)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("count", "input", "enabled"), List.of("primal", "jacobian", "vjp"));
        var saved = directory.resolve("ragged-tape.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("ragged-tape.onnx");
        Onnx.write(exported, nativeModel);
        var imported = Onnx.read(exported);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var nativeSession = Execution.on(runtime).load(nativeModel).polymorphic().compileInference();
                var decoded = Execution.on(runtime).load(imported).polymorphic().compileInference()) {
            for (var toggle : new byte[]{0, 1}) for (int steps : new int[]{0, 2}) {
                var operands = List.of(HostValue.longs(SCALAR, steps), HostValue.floats(PAIR, 3, 7),
                        HostValue.copyOf(enabled.descriptor(), new byte[]{toggle}));
                var values = nativeSession.run(operands);
                var roundTrip = decoded.run(operands);
                for (int slot = 0; slot < values.size(); slot++) {
                    assertEquals(values.get(slot).descriptor(), roundTrip.get(slot).descriptor(), backend);
                    assertArrayEquals(values.get(slot).toByteArray(), roundTrip.get(slot).toByteArray(), backend);
                }
                var value = values.getFirst().toFloatArray();
                assertEquals(steps + 2, value.length);
                if (toggle == 0 || steps == 0)
                    assertArrayEquals(steps == 0 ? new float[]{3, 7} : new float[]{3, 7, 1, 1}, value);
                float[] expected = new float[2 * value.length];
                expected[0] = value[0] / 3;
                expected[3] = value[1] / 7;
                assertEquals(Shape.of(value.length, 2), values.get(1).descriptor().shape());
                assertArrayEquals(expected, values.get(1).toFloatArray());
                assertArrayEquals(new float[]{value[0] * expected[0], value[1] * expected[3]},
                        values.getLast().toFloatArray());
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-ragged-runtime-tape");
    }

    @FunctionalInterface private interface Run { List<HostValue> execute(HostValue... values); }

    private void bothCpus(GraphProto.Builder graph, Consumer<Run> checks) throws Exception {
        bothCpus(graph, checks, true);
    }

    private void bothCpus(GraphProto.Builder graph, Consumer<Run> checks, boolean roundTrip) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var path = directory.resolve("gradient.synmodel");
        Artifacts.save(path, Onnx.read(source));
        var original = Artifacts.loadCurrent(path);
        var models = List.of(original);
        if (roundTrip) {
            var exported = directory.resolve("exported.onnx");
            Onnx.write(exported, original);
            models = List.of(original, Onnx.read(exported));
        }
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    checks.accept(values -> session.run(List.of(values)));
                }
            }
        }
    }

    private static void checkGrowing(Run run, int limit, int cutoff, double dx, double ds) {
        var results = run.execute(HostValue.doubles(PAIR, 100, 200), HostValue.doubles(PAIR, 2, 3),
                HostValue.doubles(SCALAR, 11), HostValue.doubles(SCALAR, 2),
                HostValue.longs(SCALAR, limit), HostValue.longs(SCALAR, cutoff));
        assertArrayEquals(new double[]{dx, dx}, results.getFirst().toDoubleArray());
        assertArrayEquals(new double[]{ds}, results.getLast().toDoubleArray());
    }

    private static void checkJacobian(Run run, int count, Shape shape, double diagonal) {
        var result = run.execute(HostValue.doubles(PAIR, 13, 7), HostValue.doubles(PAIR, 5, 17), HostValue.longs(SCALAR, count)).getFirst();
        assertEquals(shape, result.descriptor().shape());
        assertArrayEquals(new double[]{diagonal, 0, 0, diagonal}, result.toDoubleArray(), 0d);
    }

    private static NodeProto.Builder gradient(String y, List<String> xs, List<String> zs, List<String> outputs, String... point) {
        return NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient").addAllInput(List.of(point)).addAllOutput(outputs)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(y)))
                .addAttribute(names("xs", xs)).addAttribute(names("zs", zs));
    }

    private static AttributeProto.Builder names(String name, List<String> values) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS)
                .addAllStrings(values.stream().map(ByteString::copyFromUtf8).toList());
    }

    private static AttributeProto.Builder region(String name, GraphProto.Builder body) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(body);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, Shape shape) {
        return valueInfo(name, type.descriptor(shape));
    }

    private static ValueInfoProto.Builder variableVector(String name) {
        var port = unranked(name, NUM);
        port.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().addDimBuilder();
        return port;
    }

    private static ValueInfoProto.Builder unranked(String name, OnnxTensor type) {
        var port = ValueInfoProto.newBuilder().setName(name);
        port.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number);
        return port;
    }
}
