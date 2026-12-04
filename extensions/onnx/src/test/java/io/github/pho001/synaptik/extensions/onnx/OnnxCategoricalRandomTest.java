package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.RandomSamplingOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class OnnxCategoricalRandomTest {
    private static final List<String> PROVIDERS = List.of("xla", "iree");
    private static final int DRAWS = 1024;
    private static final double EXCLUDED = Double.NEGATIVE_INFINITY;
    @TempDir Path directory;

    @Test void seededCategoricalDrawsRoundTripWithSupportAndCheckpointReplay() throws Exception {
        var graph = GraphProto.newBuilder().setName("categorical")
                .addInput(port("p", OnnxTensor.FLOAT64, DRAWS))
                .addInput(port("logits", OnnxTensor.FLOAT64, "batch", "classes"))
                .addNode(node("Bernoulli", "p", "bits").addAttribute(seed(19.5f))
                        .addAttribute(integer("dtype", OnnxTensor.BOOL.number)))
                .addNode(node("Multinomial", "logits", "classes").addAttribute(seed(-7.25f))
                        .addAttribute(integer("dtype", OnnxTensor.INT64.number))
                        .addAttribute(integer("sample_size", DRAWS)))
                .addOutput(port("bits", OnnxTensor.BOOL, DRAWS))
                .addOutput(port("classes", OnnxTensor.INT64, "batch", DRAWS));
        var archive = directory.resolve("categorical.synmodel");
        Artifacts.save(archive, importGraph(22, graph));
        var nativeModel = Artifacts.loadCurrent(archive);
        var exported = directory.resolve("categorical.onnx");
        Onnx.write(exported, nativeModel);
        var reimported = Onnx.read(exported);

        var probabilities = new double[DRAWS];
        for (int i = 0; i < DRAWS; i++) probabilities[i] = switch (i % 4) {
            case 0 -> 0;
            case 1 -> 1;
            case 2 -> 0.25;
            default -> 0.75;
        };
        var p = HostValue.doubles(Shape.of(DRAWS), probabilities);
        var logits = HostValue.doubles(Shape.of(2, 5), EXCLUDED, EXCLUDED, EXCLUDED, -1000, EXCLUDED,
                1000, EXCLUDED, 1000 + Math.log(3), 1000 + Math.log(6), EXCLUDED);
        var inputs = List.of(p, logits);
        var checkpoint = directory.resolve("checkpoint.synmodel");
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                List<HostValue> second;
                try (var session = execution.load(nativeModel).polymorphic().compileInference()) {
                    var initial = session.snapshot();
                    var first = session.run(inputs);
                    assertDistributions(first, provider);
                    var afterFirst = session.snapshot();
                    var start = rng(initial);
                    assertArrayEquals(new long[]{start[0], start[1] + 3L * DRAWS}, rng(afterFirst), provider);
                    for (double invalid : new double[]{-0.01, 1.01, Double.NaN}) {
                        var bad = probabilities.clone();
                        bad[1] = invalid;
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(HostValue.doubles(Shape.of(DRAWS), bad), logits)), provider);
                    }
                    for (double invalid : new double[]{Double.POSITIVE_INFINITY, Double.NaN, EXCLUDED}) {
                        var bad = HostValue.doubles(Shape.of(2, 5), EXCLUDED, invalid, EXCLUDED, EXCLUDED, EXCLUDED,
                                0, 0, 0, 0, 0);
                        assertThrows(IllegalArgumentException.class, () -> session.run(List.of(p, bad)), provider);
                    }
                    assertArrayEquals(rng(afterFirst), rng(session.snapshot()), provider);
                    session.save(checkpoint);
                    second = session.run(inputs);
                    assertDistributions(second, provider);
                    assertFalse(Arrays.equals(first.getFirst().toByteArray(), second.getFirst().toByteArray()), provider);
                    session.restore(initial);
                    assertSameSamples(first, session.run(inputs), provider);
                }
                try (var resumed = execution.load(Artifacts.loadCurrent(checkpoint)).polymorphic().compileInference()) {
                    assertSameSamples(second, resumed.run(inputs), provider);
                }
                try (var roundtrip = execution.load(reimported).polymorphic().compileInference()) {
                    assertDistributions(roundtrip.run(inputs), provider);
                }
            }
        }
    }

    @Test void legacyDefaultsAndDeterministicOutcomes() throws Exception {
        var bernoulli = importGraph(15, GraphProto.newBuilder().setName("legacy_bernoulli")
                .addInput(port("p", OnnxTensor.FLOAT64, 3)).addNode(node("Bernoulli", "p", "y"))
                .addOutput(port("y", OnnxTensor.FLOAT64, 3)));
        var multinomial = importGraph(7, GraphProto.newBuilder().setName("legacy_multinomial")
                .addInput(port("logits", OnnxTensor.FLOAT64, 2, 2)).addNode(node("Multinomial", "logits", "y"))
                .addOutput(port("y", OnnxTensor.INT32, 2, 1)));
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var bits = Execution.on(runtime).load(bernoulli).compileInference();
                 var classes = Execution.on(runtime).load(multinomial).compileInference()) {
                var draws = bits.run(List.of(HostValue.doubles(Shape.of(3), 0, 1, -0.0))).getFirst();
                assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(3)), draws.descriptor(), provider);
                assertArrayEquals(new double[]{0, 1, 0}, draws.toDoubleArray(), provider);
                var indices = classes.run(List.of(HostValue.doubles(Shape.of(2, 2), EXCLUDED, -1e200, 1e200, EXCLUDED)))
                        .getFirst();
                assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(2, 1)), indices.descriptor(), provider);
                assertArrayEquals(new int[]{1, 0}, indices.toIntArray(), provider);
            }
        }
    }

    @Test void multinomialChecksTheActualRankAndConsumesOnlyTheActualBatch(@TempDir Path dir) throws Exception {
        var values = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("values")));
        var layout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var logits = RuntimeShapeOps.reshape(values, layout, true);
        var sample = RandomSamplingOps.multinomial(logits, 3, DataType.INT32, GraphRngState.fromTensor(cursor));
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(sample.output(), sample.nextState().tensor()))
                .withInputs(List.of(values, layout, cursor)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("values", "layout", "cursor"), List.of("samples", "next"));
        var saved = dir.resolve("multinomial-rank.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(saved);
        var wire = dir.resolve("multinomial-rank.onnx");
        Onnx.write(wire, cold);
        var restored = Onnx.read(wire);
        var original = importGraph(22, GraphProto.newBuilder().setName("multinomial_runtime_rank")
                .addInput(port("values", OnnxTensor.FLOAT64, "values"))
                .addInput(port("layout", OnnxTensor.INT64, "rank"))
                .addNode(node("Reshape", "values", "logits").addInput("layout").addAttribute(integer("allowzero", 1)))
                .addNode(node("Multinomial", "logits", "samples").addAttribute(integer("sample_size", 3)))
                .addOutput(port("samples", OnnxTensor.INT32, "batch", 3)));
        var flat = HostValue.doubles(Shape.of(6), EXCLUDED, -1000, EXCLUDED, 1000, EXCLUDED, EXCLUDED);
        var point = HostValue.doubles(Shape.of(4), EXCLUDED, EXCLUDED, 0, EXCLUDED);
        var start = HostValue.longs(Shape.of(2), 17, 11);
        for (var provider : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(cold, restored)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var samples = session.run(List.of(flat, HostValue.longs(Shape.of(2), 2, 3), start));
                assertArrayEquals(new int[]{1, 1, 1, 0, 0, 0}, samples.getFirst().toIntArray(), provider);
                assertArrayEquals(new long[]{17, 17}, samples.getLast().toLongArray(), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(flat, HostValue.longs(Shape.of(1), 6), start)), provider);
                var one = session.run(List.of(point, HostValue.longs(Shape.of(2), 1, 4), start));
                assertArrayEquals(new int[]{2, 2, 2}, one.getFirst().toIntArray(), provider);
                assertArrayEquals(new long[]{17, 14}, one.getLast().toLongArray(), provider);
                var empty = session.run(List.of(HostValue.doubles(Shape.of(0)), HostValue.longs(Shape.of(2), 0, 3), start));
                assertEquals(Shape.of(0, 3), empty.getFirst().descriptor().shape(), provider);
                assertArrayEquals(new long[]{17, 11}, empty.getLast().toLongArray(), provider);
            }
            try (var session = Execution.on(runtime).load(original).polymorphic().compileInference()) {
                var before = rng(session.snapshot());
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(flat, HostValue.longs(Shape.of(1), 6))), provider);
                assertArrayEquals(before, rng(session.snapshot()), provider);
                assertArrayEquals(new int[]{1, 1, 1, 0, 0, 0},
                        session.run(List.of(flat, HostValue.longs(Shape.of(2), 2, 3))).getFirst().toIntArray(), provider);
                assertArrayEquals(new long[]{before[0], before[1] + 6}, rng(session.snapshot()), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-rank-multinomial");
    }

    @Test void categoricalValidationRespectsVersionsAndNativeDescriptors() {
        var rng = GraphRngState.initial(17, 3);
        var bfloat = Tensor.input(DataType.BFLOAT16, Shape.of(2, 3));
        assertThrows(IllegalArgumentException.class,
                () -> OnnxCategoricalRandom.decode("Bernoulli", Map.of(), 15).draw(List.of(bfloat), rng));
        assertThrows(IllegalArgumentException.class,
                () -> OnnxCategoricalRandom.decode("Multinomial", Map.of(), 7).draw(List.of(bfloat), rng));
        assertEquals(bfloat.descriptor(), OnnxCategoricalRandom.decode("Bernoulli", Map.of(), 22)
                .draw(List.of(bfloat), rng).output().descriptor());
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(2, 1)),
                OnnxCategoricalRandom.decode("Multinomial", Map.of(), 22).draw(List.of(bfloat), rng).output().descriptor());
        assertThrows(IllegalArgumentException.class, () -> RandomSamplingOps.bernoulli(
                Tensor.input(DataType.INT64, Shape.scalar()), DataType.BOOL, rng));
        assertThrows(IllegalArgumentException.class, () -> RandomSamplingOps.multinomial(
                Tensor.input(DataType.FLOAT32, Shape.of(2)), 1, DataType.INT64, rng));
        assertThrows(IllegalArgumentException.class, () -> RandomSamplingOps.multinomial(
                Tensor.input(DataType.FLOAT32, Shape.of(2, 0)), 1, DataType.INT64, rng));
        assertThrows(IllegalArgumentException.class, () -> RandomSamplingOps.multinomial(bfloat, -1, DataType.INT64, rng));
        assertThrows(IllegalArgumentException.class, () -> RandomSamplingOps.multinomial(bfloat, 1, DataType.BOOL, rng));
    }

    private ModelArtifact importGraph(int opset, GraphProto.Builder graph) throws Exception {
        var file = directory.resolve(graph.getName() + ".onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(opset == 7 ? 3 : 8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(file);
    }

    private static void assertDistributions(List<HostValue> actual, String provider) {
        assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(DRAWS)), actual.getFirst().descriptor(), provider);
        var bits = actual.getFirst().toByteArray();
        var hits = new int[4];
        for (int i = 0; i < bits.length; i++) {
            assertTrue(bits[i] == 0 || bits[i] == 1, provider);
            hits[i % 4] += bits[i];
        }
        assertEquals(0, hits[0], provider);
        assertEquals(DRAWS / 4, hits[1], provider);
        assertEquals(0.25, hits[2] / (DRAWS / 4.0), 0.1, provider);
        assertEquals(0.75, hits[3] / (DRAWS / 4.0), 0.1, provider);

        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, DRAWS)), actual.get(1).descriptor(), provider);
        var classes = actual.get(1).toLongArray();
        var counts = new int[5];
        for (int i = 0; i < DRAWS; i++) {
            assertEquals(3L, classes[i], provider);
            long index = classes[DRAWS + i];
            assertTrue(index == 0 || index == 2 || index == 3, provider);
            counts[(int) index]++;
        }
        assertEquals(0.1, counts[0] / (double) DRAWS, 0.05, provider);
        assertEquals(0.3, counts[2] / (double) DRAWS, 0.07, provider);
        assertEquals(0.6, counts[3] / (double) DRAWS, 0.07, provider);
    }

    private static void assertSameSamples(List<HostValue> expected, List<HostValue> actual, String provider) {
        assertEquals(expected.stream().map(HostValue::descriptor).toList(),
                actual.stream().map(HostValue::descriptor).toList(), provider);
        for (int i = 0; i < expected.size(); i++)
            assertArrayEquals(expected.get(i).toByteArray(), actual.get(i).toByteArray(), provider);
    }

    private static long[] rng(StateSnapshot snapshot) {
        var entries = snapshot.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).toList();
        assertEquals(1, entries.size());
        return snapshot.data(entries.getFirst().name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
    }

    private static NodeProto.Builder node(String op, String input, String output) {
        return NodeProto.newBuilder().setOpType(op).addInput(input).addOutput(output);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder seed(float value) {
        return AttributeProto.newBuilder().setName("seed").setType(AttributeProto.AttributeType.FLOAT).setF(value);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, Object... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number).getShapeBuilder();
        for (Object dimension : dimensions) {
            var dim = shape.addDimBuilder();
            if (dimension instanceof String symbol) dim.setDimParam(symbol);
            else dim.setDimValue(((Number) dimension).longValue());
        }
        return info;
    }
}
