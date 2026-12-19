package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxRecordedSampleGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape ROW = Shape.of(1);
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final OnnxTensor INT = OnnxTensor.INT64;
    private static final OnnxTensor BOOL = OnnxTensor.BOOL;
    private static final float X = 2;
    private static final float POINT = 5;

    @TempDir Path directory;

    @ParameterizedTest
    @CsvSource({"xla,false", "xla,true", "iree,false", "iree,true"})
    void sequenceLoopRecordsNumericSamplesAndOnlyCommitsForwardDraws(String backend, boolean conditional) throws IOException {
        var model = load(loop(conditional));
        assertFalse(draws(model, "dx"), "same-point gradient must read, not redraw, the samples");
        assertTrue(draws(model, "point_dx"), "local replacement must execute its own stochastic primal");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(directory.resolve("export.onnx"), model));
        assertTrue(refusal.getMessage().contains("Private RNG"), refusal::getMessage);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var before = session.snapshot();
            var empty = session.run(loopInputs(X, 0, flags(true, false), POINT, 0, flags(false, true)));
            assertArrayEquals(new float[]{X}, empty.getFirst().toFloatArray());
            checkLoopGradient(empty, X);
            assertArrayEquals(new float[]{2 * POINT}, empty.get(2).toFloatArray());
            assertEquals(counter(before), counter(session.snapshot()));

            var original = session.run(loopInputs(X, 2, flags(false, true), POINT, 2, flags(true, false)));
            var after = session.snapshot();
            checkLoopGradient(original, X, false, true);
            assertEquals(counter(before) + (conditional ? 3 : 6), counter(after));
            session.restore(before);
            var atReplacement = session.run(loopInputs(POINT, 2, flags(true, false), X, 0, flags(false, false)));
            checkLoopGradient(atReplacement, POINT, true, false);
            assertArrayEquals(atReplacement.get(1).toFloatArray(), original.get(2).toFloatArray(), 1e-4f);
            session.restore(after);
            var invalid = assertThrows(IllegalArgumentException.class,
                    () -> session.run(loopInputs(X, 2, flags(true, false), POINT, 3, flags(true, false))));
            assertEquals("Index is outside its data axis", invalid.getMessage());
            assertEquals(counter(after), counter(session.snapshot()));
        }
    }

    @ParameterizedTest
    @CsvSource({"xla,FLOAT32", "iree,FLOAT32", "xla,FLOAT16", "iree,BFLOAT16"})
    void reverseScanUsesSamplesInTraversalOrder(String backend, OnnxTensor sampleType) throws IOException {
        var stream = Shape.ofDimensions(new StaticDimension(1), OnnxValueTypes.unknown());
        var body = GraphProto.newBuilder().setName("scan_body").setDocString("Draw in traversal order")
                .addInput(valueInfo("row", FLOAT.descriptor(ROW))).addOutput(valueInfo("product", FLOAT.descriptor(ROW)))
                .addNode(draw("RandomNormalLike", "sample", 63, "row").addAttribute(integer("dtype", sampleType.number)));
        var gain = "sample";
        if (sampleType != FLOAT) {
            gain = "gain";
            body.addNode(node("Cast", gain, "sample").addAttribute(integer("to", FLOAT.number)));
        }
        body.addNode(node("Mul", "product", "row", gain));
        var graph = GraphProto.newBuilder().setName("numeric_scan").addInput(valueInfo("x", FLOAT.descriptor(stream)))
                .addNode(node("Scan", "y", "x").addAttribute(region("body", body)).addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(ints("scan_input_axes", 1)).addAttribute(ints("scan_input_directions", 1))
                        .addAttribute(ints("scan_output_axes", 1)))
                .addNode(loss()).addNode(gradient("dx", "x"))
                .addOutput(valueInfo("y", FLOAT.descriptor(stream))).addOutput(valueInfo("dx", FLOAT.descriptor(stream)));
        var model = load(graph, sampleType == OnnxTensor.BFLOAT16 ? 22 : 19);
        assertFalse(draws(model, "dx"), "same-point gradient must not contain a random draw");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var input = new float[]{2, -3, 5};
            for (var lanes : List.of(input, new float[0])) {
                var before = counter(session.snapshot());
                var values = session.run(List.of(HostValue.floats(Shape.of(1, lanes.length), lanes)));
                var y = values.getFirst().toFloatArray();
                var expected = new float[lanes.length];
                for (int i = 0; i < lanes.length; i++) {
                    var sampleProduct = y[lanes.length - 1 - i];
                    expected[i] = 2 * sampleProduct * sampleProduct / lanes[i];
                }
                assertArrayEquals(expected, values.getLast().toFloatArray(), 1e-4f);
                assertEquals(before + 2L * lanes.length, counter(session.snapshot()));
            }
        }
    }

    private static void checkLoopGradient(List<HostValue> values, float x, boolean... sampled) {
        var y = values.getFirst().toFloatArray();
        assertEquals(sampled.length + 1, y.length);
        assertEquals(x, y[0]);
        // The sequence starts with x; each appended value is (x+1) times a fixed gain, or x if skipped.
        float expected = 2 * x;
        for (int i = 0; i < sampled.length; i++) {
            if (sampled[i]) expected += 2 * y[i + 1] * y[i + 1] / (x + 1);
            else {
                assertEquals(x, y[i + 1]);
                expected += 2 * x;
            }
        }
        assertArrayEquals(new float[]{expected}, values.get(1).toFloatArray(), 1e-4f);
    }

    private static GraphProto.Builder loop(boolean conditional) {
        var row = FLOAT.descriptor(ROW);
        var sequence = new ValueType.Sequence(new ValueType.Tensor(row));
        var draws = GraphProto.newBuilder().setName("draw_gain")
                .addNode(draw("RandomUniform", "uniform", 19).addAttribute(ints("shape", 1)))
                .addNode(draw("RandomNormalLike", "normal", 43, "x"))
                .addNode(node("Add", "gain", "uniform", "normal"))
                .addNode(node("Add", "scale", "x", "one"))
                .addNode(node("Mul", "drawn", "gain", "scale"))
                .addOutput(valueInfo("drawn", row));
        var body = GraphProto.newBuilder().setName("append_samples")
                .addInput(valueInfo("i", INT.descriptor(SCALAR))).addInput(valueInfo("active", BOOL.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("history", sequence)).addNode(node("Gather", "selected", "flags", "i"));
        if (conditional) {
            var skip = GraphProto.newBuilder().setName("skip_gain")
                    .addNode(node("Identity", "unchanged", "x")).addOutput(valueInfo("unchanged", row));
            body.addNode(node("If", "item", "selected").addAttribute(region("then_branch", draws))
                    .addAttribute(region("else_branch", skip)));
        } else {
            body.addAllNode(draws.getNodeList()).addNode(node("Where", "item", "selected", "drawn", "x"));
        }
        body.addNode(node("SequenceInsert", "appended", "history", "item"))
                .addNode(node("Identity", "again", "active"))
                .addOutput(valueInfo("again", BOOL.descriptor(SCALAR))).addOutput(OnnxValueTypes.port("appended", sequence));
        return GraphProto.newBuilder().setName("numeric_sequence_loop")
                .addInput(valueInfo("x", row)).addInput(valueInfo("steps", INT.descriptor(SCALAR)))
                .addInput(valueInfo("flags", BOOL.descriptor(Shape.of(2)))).addInput(valueInfo("point", row))
                .addInput(valueInfo("point_steps", INT.descriptor(SCALAR))).addInput(valueInfo("point_flags", BOOL.descriptor(Shape.of(2))))
                .addInitializer(tensor("enter", BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("one", FLOAT, SCALAR).addFloatData(1))
                .addNode(node("SequenceConstruct", "initial", "x"))
                .addNode(node("Loop", "samples", "steps", "enter", "initial").addAttribute(region("body", body)))
                .addNode(node("ConcatFromSequence", "y", "samples").addAttribute(integer("axis", 0)))
                .addNode(loss()).addNode(gradient("dx", "x", "steps", "flags"))
                .addNode(gradient("point_dx", "point", "point_steps", "point_flags"))
                .addOutput(valueInfo("y", FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))))
                .addOutput(valueInfo("dx", row)).addOutput(valueInfo("point_dx", row));
    }

    private static List<HostValue> loopInputs(float x, long steps, HostValue flags, float point, long pointSteps, HostValue pointFlags) {
        return List.of(HostValue.floats(ROW, x), HostValue.longs(SCALAR, steps), flags,
                HostValue.floats(ROW, point), HostValue.longs(SCALAR, pointSteps), pointFlags);
    }

    private static HostValue flags(boolean first, boolean second) {
        return HostValue.copyOf(BOOL.descriptor(Shape.of(2)), new byte[]{(byte) (first ? 1 : 0), (byte) (second ? 1 : 0)});
    }

    private static NodeProto.Builder loss() {
        return node("ReduceSumSquare", "loss", "y").addAttribute(integer("keepdims", 0));
    }

    private static NodeProto.Builder gradient(String output, String point, String... fixed) {
        var result = node("Gradient", output, point).setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(bytes("loss")))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(bytes("x")));
        if (fixed.length == 0) return result;
        var zs = AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                .addStrings(bytes("steps")).addStrings(bytes("flags"));
        return result.addAllInput(List.of(fixed)).addAttribute(zs);
    }

    private static NodeProto.Builder draw(String kind, String output, float seed, String... inputs) {
        return node(kind, output, inputs).addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(seed));
    }

    private static AttributeProto.Builder ints(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addInts(value);
    }

    private static AttributeProto.Builder region(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(graph);
    }

    private static ByteString bytes(String name) { return ByteString.copyFromUtf8(name); }

    private ModelArtifact load(GraphProto.Builder graph) throws IOException {
        return load(graph, 19);
    }

    private ModelArtifact load(GraphProto.Builder graph, int opset) throws IOException {
        var source = Files.write(directory.resolve("samples.onnx"), ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var nativeFile = directory.resolve("samples.synmodel");
        Artifacts.save(nativeFile, Onnx.read(source));
        return Artifacts.load(nativeFile);
    }

    private static long counter(StateSnapshot snapshot) {
        var rng = snapshot.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        return snapshot.data(rng.name()).getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, 1);
    }

    private static boolean draws(ModelArtifact model, String output) {
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        var kernel = steps.stream().filter(StructuredGraph.Kernel.class::isInstance).map(StructuredGraph.Kernel.class::cast)
                .filter(step -> step.outputs().stream().anyMatch(port -> port.name().equals(output))).findFirst().orElseThrow();
        var pending = new ArrayDeque<Graph>();
        pending.add(kernel.graph().graph().graph());
        while (!pending.isEmpty()) for (var node : pending.removeLast().nodes()) switch (node.operation()) {
            case GraphOperation.Primitive p when p.operation() instanceof StructuredOperation.RandomDraw -> { return true; }
            case GraphOperation.Scan scan -> pending.add(scan.body().graph());
            case GraphOperation.RuntimeLoop loop -> pending.add(loop.body().graph());
            case GraphOperation.If branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
            case GraphOperation.RuntimeIf branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
            case GraphOperation.While loop -> { pending.add(loop.condition().graph()); pending.add(loop.body().graph()); }
            default -> { }
        }
        return false;
    }
}
