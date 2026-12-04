package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.extensions.onnx.OnnxTensor.*;
import static org.junit.jupiter.api.Assertions.*;

class OnnxTypedSignalRandomTest {
    private static final List<String> PROVIDERS = List.of("xla", "iree");
    private static final List<OnnxTensor> INTEGERS = List.of(UINT8, INT8, UINT16, INT16, UINT32, UINT64);
    private static final List<Fp8> FP8 = List.of(new Fp8(FLOAT8E4M3FN, 0x30, 0x38, 0x40, 0x80),
            new Fp8(FLOAT8E4M3FNUZ, 0x38, 0x40, 0x48, 0), new Fp8(FLOAT8E5M2, 0x38, 0x3c, 0x40, 0x80),
            new Fp8(FLOAT8E5M2FNUZ, 0x3c, 0x40, 0x44, 0));
    private static final int LANES = 256;
    @TempDir Path directory;

    @Test void integerBernoulliAndMelOutputsKeepLogicalWidthsAcrossFormats() throws Exception {
        var bernoulliInputs = List.of(HostValue.doubles(Shape.of(4), 0, 1, 1, 0));
        var melInputs = List.of(HostValue.longs(Shape.scalar(), 3), HostValue.longs(Shape.scalar(), 16),
                HostValue.longs(Shape.scalar(), 8192), HostValue.floats(Shape.scalar(), 0),
                HostValue.floats(Shape.scalar(), 4096));
        var legacyBernoulli = roundTrip(15, bernoulliGraph("bernoulli15"));
        var currentBernoulli = roundTrip(22, bernoulliGraph("bernoulli22"));
        var mel = roundTrip(17, melGraph());
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (var models : List.of(legacyBernoulli, currentBernoulli)) {
                    for (var model : models) {
                        try (var session = execution.load(model).compileInference()) {
                            var before = rng(session.snapshot());
                            assertIntegerOutputs(session.run(bernoulliInputs), Shape.of(4), new long[]{0, 1, 1, 0});
                            assertArrayEquals(new long[]{before[0], before[1] + 4L * INTEGERS.size()}, rng(session.snapshot()));
                        }
                    }
                }
                for (var model : mel) {
                    try (var session = execution.load(model).polymorphic().compileInference()) {
                        var expected = new long[27];
                        expected[0] = expected[4] = expected[11] = 1;
                        assertIntegerOutputs(session.run(melInputs), Shape.of(9, 3), expected);
                    }
                }
            }
        }
    }

    @Test void fp8DropoutPreservesInactiveStorageAndThreadsTrainingRngAcrossFormats() throws Exception {
        var graph = dropoutGraph();
        assertThrows(IOException.class, () -> importGraph(21, graph));
        var models = roundTrip(22, graph);
        var inactive = dropoutArguments(false, false);
        var zero = dropoutArguments(true, true);
        var active = dropoutArguments(true, false);
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                List<HostValue> initialDraw = null;
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var initial = session.snapshot();
                        assertInactive(inactive, session.run(inactive));
                        assertInactive(zero, session.run(zero));
                        assertArrayEquals(rng(initial), rng(session.snapshot()));
                        var first = session.run(active);
                        assertActive(active, first);
                        var before = rng(initial);
                        assertArrayEquals(new long[]{before[0], before[1] + 6L * LANES}, rng(session.snapshot()));
                        var second = session.run(active);
                        assertActive(active, second);
                        assertFalse(java.util.Arrays.equals(first.get(1).toByteArray(), second.get(1).toByteArray()));
                        if (initialDraw == null) initialDraw = first;
                        else assertSameValues(initialDraw, first);
                        session.restore(initial);
                        assertSameValues(first, session.run(active));
                    }
                }
            }
        }
    }

    @Test void rejectsLogicalDtypesOutsidePinnedSchemas() throws Exception {
        var bernoulli = GraphProto.newBuilder().setName("bad_bernoulli").addInput(port("p", FLOAT32, 4))
                .addOutput(port("out", UINT4, 4)).addNode(NodeProto.newBuilder().setOpType("Bernoulli")
                        .addInput("p").addOutput("out").addAttribute(integer("dtype", UINT4.number)));
        assertThrows(IOException.class, () -> importGraph(22, bernoulli));
        for (var forbidden : List.of(FLOAT8E8M0, FLOAT4E2M1)) {
            for (boolean data : List.of(true, false)) {
                var dataType = data ? forbidden : FLOAT32;
                var ratioType = data ? FLOAT32 : forbidden;
                var graph = GraphProto.newBuilder().setName("bad_dropout").addInput(port("x", dataType, LANES))
                        .addInput(port("r", ratioType)).addOutput(port("y", dataType, LANES))
                        .addNode(NodeProto.newBuilder().setOpType("Dropout").addInput("x").addInput("r").addOutput("y"));
                assertThrows(IOException.class, () -> importGraph(22, graph));
            }
        }
    }

    private static GraphProto.Builder bernoulliGraph(String name) {
        var graph = GraphProto.newBuilder().setName(name).addInput(port("p", FLOAT64, 4));
        for (var type : INTEGERS) {
            String out = type.name();
            graph.addNode(NodeProto.newBuilder().setOpType("Bernoulli").addInput("p").addOutput(out)
                    .addAttribute(integer("dtype", type.number))).addOutput(port(out, type, 4));
        }
        return graph;
    }

    private static GraphProto.Builder melGraph() {
        var graph = GraphProto.newBuilder().setName("mel17").addInput(port("count", INT64)).addInput(port("dft", INT64))
                .addInput(port("rate", INT64)).addInput(port("low", FLOAT32)).addInput(port("high", FLOAT32));
        for (var type : INTEGERS) {
            String out = type.name();
            graph.addNode(NodeProto.newBuilder().setOpType("MelWeightMatrix").addOutput(out)
                    .addAllInput(List.of("count", "dft", "rate", "low", "high"))
                    .addAttribute(integer("output_datatype", type.number))).addOutput(port(out, type, 9, 3));
        }
        return graph;
    }

    private static GraphProto.Builder dropoutGraph() {
        var graph = GraphProto.newBuilder().setName("fp8_dropout").addInput(port("mode", BOOL));
        for (int i = 0; i < FP8.size(); i++) graph.addInput(port("x" + i, FP8.get(i).type(), LANES));
        for (int i = 0; i < FP8.size(); i++) graph.addInput(port("r" + i, FP8.get(i).type()));
        graph.addInput(port("x4", FLOAT32, LANES)).addInput(port("r4", FLOAT32));
        for (int i = 0; i < FP8.size(); i++)
            addDropout(graph, i, "x" + i, "r" + ((i + 1) % FP8.size()), FP8.get(i).type());
        addDropout(graph, 4, "x4", "r0", FLOAT32);
        addDropout(graph, 5, "x0", "r4", FP8.getFirst().type());
        graph.addNode(NodeProto.newBuilder().setOpType("Dropout").addInput("x0").addInput("r0").addOutput("inference"))
                .addOutput(port("inference", FP8.getFirst().type(), LANES));
        return graph;
    }

    private static void addDropout(GraphProto.Builder graph, int i, String data, String ratio, OnnxTensor type) {
        graph.addNode(NodeProto.newBuilder().setOpType("Dropout").addAllInput(List.of(data, ratio, "mode"))
                        .addOutput("y" + i).addOutput("mask" + i).addAttribute(integer("seed", 1947 + i)))
                .addOutput(port("y" + i, type, LANES)).addOutput(port("mask" + i, BOOL, LANES));
    }

    private static List<HostValue> dropoutArguments(boolean mode, boolean zero) {
        var result = new ArrayList<HostValue>();
        result.add(HostValue.copyOf(BOOL.descriptor(Shape.scalar()), new byte[]{(byte) (mode ? 1 : 0)}));
        for (var fp8 : FP8) {
            var bits = IntStream.range(0, LANES).map(i -> mode && !zero ? fp8.one() : i).toArray();
            result.add(fp8Value(fp8.type(), Shape.of(LANES), bits));
        }
        for (var fp8 : FP8) result.add(fp8Value(fp8.type(), Shape.scalar(), zero ? fp8.zero() : fp8.half()));
        var floats = new float[LANES];
        java.util.Arrays.fill(floats, 1f);
        result.add(HostValue.floats(Shape.of(LANES), floats));
        result.add(HostValue.floats(Shape.scalar(), zero ? -0f : .5f));
        return result;
    }

    private static HostValue fp8Value(OnnxTensor type, Shape shape, int... bits) {
        var bytes = ByteBuffer.allocate(bits.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int bit : bits) bytes.putInt(bit);
        return HostValue.copyOf(type.descriptor(shape), bytes.array());
    }

    private static void assertInactive(List<HostValue> args, List<HostValue> values) {
        for (int i = 0; i < 6; i++) {
            assertSameValue(args.get(i < 4 ? i + 1 : i == 4 ? 9 : 1), values.get(i * 2));
            for (byte kept : values.get(i * 2 + 1).toByteArray()) assertEquals(1, kept);
        }
        assertSameValue(args.get(1), values.getLast());
    }

    private static void assertActive(List<HostValue> args, List<HostValue> values) {
        for (int i = 0; i < 6; i++) {
            var y = values.get(i * 2);
            var mask = values.get(i * 2 + 1);
            var bits = mask.toByteArray();
            assertEquals(BOOL.descriptor(Shape.of(LANES)), mask.descriptor());
            var expected = IntStream.range(0, LANES).map(j -> bits[j] == 0 ? 0 : 1).toArray();
            int kept = IntStream.of(expected).sum();
            assertTrue(kept > LANES / 4 && kept < LANES * 3 / 4);
            if (i == 4) {
                var lanes = new float[LANES];
                for (int j = 0; j < LANES; j++) lanes[j] = 2 * expected[j];
                assertSameValue(HostValue.floats(Shape.of(LANES), lanes), y);
            } else {
                var fp8 = FP8.get(i == 5 ? 0 : i);
                for (int j = 0; j < LANES; j++) expected[j] *= fp8.two();
                assertSameValue(fp8Value(fp8.type(), Shape.of(LANES), expected), y);
            }
        }
        assertSameValue(args.get(1), values.getLast());
    }

    private static void assertIntegerOutputs(List<HostValue> values, Shape shape, long[] expected) {
        assertEquals(INTEGERS.size(), values.size());
        for (int i = 0; i < INTEGERS.size(); i++) {
            var type = INTEGERS.get(i);
            var value = values.get(i);
            assertEquals(type.descriptor(shape), value.descriptor());
            if (type.type == DataType.INT64) assertArrayEquals(expected, value.data().toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            else assertArrayEquals(java.util.Arrays.stream(expected).mapToInt(Math::toIntExact).toArray(), value.toIntArray());
        }
    }

    private static void assertSameValues(List<HostValue> expected, List<HostValue> actual) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) assertSameValue(expected.get(i), actual.get(i));
    }

    private static void assertSameValue(HostValue expected, HostValue actual) {
        assertEquals(expected.descriptor(), actual.descriptor());
        assertArrayEquals(expected.toByteArray(), actual.toByteArray());
    }

    private static long[] rng(StateSnapshot snapshot) {
        var name = snapshot.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG)
                .findFirst().orElseThrow().name();
        return snapshot.data(name).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
    }

    private List<ModelArtifact> roundTrip(int opset, GraphProto.Builder graph) throws Exception {
        var model = importGraph(opset, graph);
        var artifact = directory.resolve(graph.getName() + ".synmodel");
        Artifacts.save(artifact, model);
        var stored = Artifacts.loadCurrent(artifact);
        var exported = directory.resolve(graph.getName() + "-exported.onnx");
        Onnx.write(exported, stored);
        return List.of(stored, Onnx.read(exported));
    }

    private ModelArtifact importGraph(int opset, GraphProto.Builder graph) throws IOException {
        var source = directory.resolve(graph.getName() + "-source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(source);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dims) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long dimension : dims) shape.addDimBuilder().setDimValue(dimension);
        return value;
    }

    private record Fp8(OnnxTensor type, int half, int one, int two, int zero) {}
}
