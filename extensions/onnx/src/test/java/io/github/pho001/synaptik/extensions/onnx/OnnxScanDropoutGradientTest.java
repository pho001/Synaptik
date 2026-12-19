package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.StructuredGraph;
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
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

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
import static io.github.pho001.synaptik.extensions.onnx.OnnxStructuredGradientTest.splitmix;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxScanDropoutGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape STREAM = Shape.ofDimensions(new StaticDimension(2), OnnxValueTypes.unknown());
    private static final long SEED = 71;
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void structuredReverseScanUsesTheActualMasksAndKeepsReplacementDrawsLocal(boolean nested) throws Exception {
        var row = FLOAT.descriptor(Shape.of(2));
        var body = GraphProto.newBuilder().setName("sample").setDocString("Draw in traversal order")
                .addInput(valueInfo("sample", row)).addOutput(valueInfo("kept", row));
        var draw = node("Dropout", nested ? "drawn" : "kept", "sample", "ratio", "training").setName("draw_chunk")
                .addAttribute(integer("seed", SEED));
        if (nested) {
            var yes = GraphProto.newBuilder().setName("active_chunk").addNode(draw).addOutput(valueInfo("drawn", row));
            var negative = GraphProto.newBuilder().setName("negative_chunk")
                    .addNode(node("Neg", "negated", "sample")).addOutput(valueInfo("negated", row));
            var selected = GraphProto.newBuilder().setName("select_chunk")
                    .addInitializer(tensor("first_index", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                    .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0))
                    .addNode(node("Gather", "first", "sample", "first_index"))
                    .addNode(node("Greater", "positive", "first", "zero"))
                    .addNode(node("If", "selected", "positive").addAttribute(branch("then_branch", yes))
                            .addAttribute(branch("else_branch", negative)))
                    .addOutput(valueInfo("selected", row));
            var inactive = GraphProto.newBuilder().setName("inactive_chunk")
                    .addNode(node("Identity", "plain", "sample")).addOutput(valueInfo("plain", row));
            body.addNode(node("If", "kept", "training").addAttribute(branch("then_branch", selected))
                    .addAttribute(branch("else_branch", inactive)));
        } else body.addNode(draw);
        var graph = GraphProto.newBuilder().setName("reverse_stochastic_scan")
                .addInput(valueInfo("x", FLOAT.descriptor(STREAM))).addInput(valueInfo("point", FLOAT.descriptor(STREAM)))
                .addInput(valueInfo("ratio", FLOAT.descriptor(SCALAR))).addInput(valueInfo("point_ratio", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("training", OnnxTensor.BOOL.descriptor(SCALAR)))
                .addNode(node("Scan", "y", "x").setName("reverse_dropout")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body))
                        .addAttribute(integer("num_scan_inputs", 1)).addAttribute(axis("scan_input_axes", 1))
                        .addAttribute(axis("scan_input_directions", 1)).addAttribute(axis("scan_output_axes", 1)))
                .addNode(node("ReduceSumSquare", "loss", "y").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "x", "ratio")).addNode(gradient("dp", "point", "point_ratio"))
                .addOutput(valueInfo("y", FLOAT.descriptor(STREAM))).addOutput(valueInfo("dx", FLOAT.descriptor(STREAM)))
                .addOutput(valueInfo("dp", FLOAT.descriptor(STREAM)));
        var wire = directory.resolve("reverse-scan.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(wire, wire);
        var file = directory.resolve("reverse-scan.synmodel");
        Artifacts.save(file, Onnx.read(wire));
        var model = Artifacts.load(file);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertFalse(draws(steps, "dx"), "same-point Scan derivative must not execute a draw");
        assertTrue(draws(steps, "dp"), "replacement Scan requires its own draw");

        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        var data = HostValue.floats(Shape.of(2, 3), 1, -2, 3, 5, 6, 7);
        var other = HostValue.floats(Shape.of(2, 2), 8, 9, -11, 12);
        var empty = HostValue.floats(Shape.of(2, 0));
        var half = HostValue.floats(SCALAR, .5f);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            for (var example : List.of(List.of(data, other), List.of(empty, other), List.of(data, empty))) {
                for (boolean active : List.of(true, false)) {
                    var mode = HostValue.copyOf(OnnxTensor.BOOL.descriptor(SCALAR), new byte[]{(byte) (active ? 1 : 0)});
                    var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                    var result = session.run(List.of(example.getFirst(), example.getLast(), half, half, mode));
                    var original = expected(example.getFirst(), active, nested, before[1]);
                    assertEquals(example.getFirst().descriptor().shape(), result.get(0).descriptor().shape(), backend);
                    assertEquals(example.getFirst().descriptor().shape(), result.get(1).descriptor().shape(), backend);
                    assertEquals(example.getLast().descriptor().shape(), result.get(2).descriptor().shape(), backend);
                    assertArrayEquals(original.values(), result.get(0).toFloatArray(), backend);
                    assertArrayEquals(original.gradient(), result.get(1).toFloatArray(), backend);
                    assertArrayEquals(expected(example.getLast(), active, nested, before[1]).gradient(), result.get(2).toFloatArray(), backend);
                    long[] committed = {before[0], original.cursor()};
                    assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
                }
            }
            var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var enabled = HostValue.copyOf(OnnxTensor.BOOL.descriptor(SCALAR), new byte[]{1});
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(data, other, half, HostValue.floats(SCALAR, 1.5f), enabled)));
            assertArrayEquals(before, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reverseScanUsesRaggedMasksAtTheSamePoint(String backend) throws Exception {
        var scalar = FLOAT.descriptor(SCALAR);
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var lengths = OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var data = FLOAT.descriptor(Shape.of(4));
        var body = GraphProto.newBuilder().setName("ragged_mask")
                .addInput(valueInfo("carry", scalar)).addInput(valueInfo("length", count))
                .addNode(node("Unsqueeze", "end", "length", "start"))
                .addNode(node("Slice", "row", "x", "start", "end"))
                .addNode(node("Dropout", "drawn", "row", "ratio", "training").addAttribute(integer("seed", SEED)))
                .addNode(node("ReduceSum", "sum", "drawn").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "next", "carry", "sum")).addOutput(valueInfo("next", scalar));
        var graph = GraphProto.newBuilder().setName("reverse_ragged_scan")
                .addInput(valueInfo("x", data)).addInput(valueInfo("lengths", lengths)).addInput(valueInfo("point_lengths", lengths))
                .addInput(valueInfo("ratio", scalar)).addInput(valueInfo("point_ratio", scalar)).addInput(valueInfo("training", flag))
                .addInitializer(tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0))
                .addNode(node("Scan", "loss", "zero", "lengths").addAttribute(branch("body", body))
                        .addAttribute(integer("num_scan_inputs", 1)).addAttribute(axis("scan_input_directions", 1)))
                .addNode(raggedGradient("dx", "lengths", "ratio")).addNode(raggedGradient("dp", "point_lengths", "point_ratio"))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", data)).addOutput(valueInfo("dp", data));
        var wire = directory.resolve("ragged-scan.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(wire, wire);
        var artifact = directory.resolve("ragged-scan.synmodel");
        Artifacts.save(artifact, Onnx.read(wire));
        var model = Artifacts.load(artifact);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertFalse(draws(steps, "dx"), "original reverse traversal must use the recorded rows");
        assertTrue(draws(steps, "dp"), "the changed point has its own lengths and draws");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var values = new float[]{2, 3, 5, 7};
            var input = HostValue.floats(Shape.of(4), values);
            var point = HostValue.longs(Shape.of(2), 1, 3);
            var half = HostValue.floats(SCALAR, .5f);
            var enabled = HostValue.copyOf(flag, new byte[]{1});
            for (int[] prefix : List.of(new int[]{2, 0, 4}, new int[0])) {
                var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                var stream = HostValue.longs(Shape.of(prefix.length), java.util.Arrays.stream(prefix).asLongStream().toArray());
                var result = session.run(List.of(input, stream, point, half, half, enabled));
                var dx = raggedGradient(prefix, before[1]);
                float loss = 0;
                for (int i = 0; i < values.length; i++) loss += dx[i] * values[i];
                assertArrayEquals(new float[]{loss}, result.getFirst().toFloatArray());
                assertArrayEquals(dx, result.get(1).toFloatArray());
                assertArrayEquals(raggedGradient(new int[]{1, 3}, before[1]), result.getLast().toFloatArray());
                assertArrayEquals(new long[]{before[0], before[1] + java.util.Arrays.stream(prefix).sum()},
                        session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
            var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(input, HostValue.longs(Shape.of(1), 2), point,
                    half, HostValue.floats(SCALAR, 1.5f), enabled)));
            assertArrayEquals(before, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
        var exported = directory.resolve("ragged-standard.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(exported, model));
        assertTrue(refusal.getMessage().contains("Private RNG"), refusal::getMessage);
        assertFalse(Files.exists(exported));
    }

    @ParameterizedTest
    @CsvSource({"xla, false", "iree, false", "xla, true", "iree, true"})
    void samePointReusesVariableUniformRowsInLoopAndScan(String backend, boolean loop) throws Exception {
        var scalar = FLOAT.descriptor(SCALAR);
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var lengths = OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var data = FLOAT.descriptor(Shape.of(4));
        float seed = 43;
        var body = GraphProto.newBuilder().setName("ragged_samples");
        if (loop) body.addInput(valueInfo("step", count)).addInput(valueInfo("active", flag));
        body.addInput(valueInfo("carry", scalar));
        if (loop) body.addNode(node("Gather", "width", "lengths", "step"));
        else body.addInput(valueInfo("width", count));
        body.addNode(node("Unsqueeze", "end", "width", "start"))
                .addNode(node("Slice", "row", "x", "start", "end"))
                .addNode(node("RandomUniformLike", "sample", "row")
                        .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(seed)))
                .addNode(node("Mul", "weighted", "row", "sample"))
                .addNode(node("ReduceSum", "sum", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "next", "carry", "sum"));
        if (loop) body.addOutput(valueInfo("active", flag));
        body.addOutput(valueInfo("next", scalar));
        var graph = GraphProto.newBuilder().setName("variable_uniform")
                .addInput(valueInfo("x", data)).addInput(valueInfo("lengths", lengths)).addInput(valueInfo("point_lengths", lengths))
                .addInitializer(tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0));
        if (loop) {
            graph.addInitializer(tensor("active", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                    .addNode(node("Size", "steps", "lengths"))
                    .addNode(node("Loop", "loss", "steps", "active", "zero").addAttribute(branch("body", body)));
        } else graph.addNode(node("Scan", "loss", "zero", "lengths").addAttribute(branch("body", body))
                .addAttribute(integer("num_scan_inputs", 1)).addAttribute(axis("scan_input_directions", 1)));
        for (var point : List.of("lengths", "point_lengths")) {
            graph.addNode(node("Gradient", point.equals("lengths") ? "dx" : "dp", "x", point).setDomain(TRAINING)
                    .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(bytes("loss")))
                    .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(bytes("x")))
                    .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS).addStrings(bytes("lengths"))));
        }
        graph.addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", data)).addOutput(valueInfo("dp", data));
        var wire = directory.resolve("variable-uniform.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(wire, wire);
        var saved = directory.resolve("variable-uniform.synmodel");
        Artifacts.save(saved, Onnx.read(wire));
        var model = Artifacts.load(saved);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertFalse(draws(steps, "dx"), "same-point derivative must consume the sampled rows");
        assertTrue(draws(steps, "dp"), "changed geometry must use its own draws");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        long key = Integer.toUnsignedLong(Float.floatToRawIntBits(seed));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var values = new float[]{2, 3, 5, 7};
            var input = HostValue.floats(Shape.of(4), values);
            var point = HostValue.longs(Shape.of(2), 1, 3);
            for (long[] widths : List.of(new long[]{2, 0, 4}, new long[0])) {
                var old = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                var actual = session.run(List.of(input, HostValue.longs(Shape.of(widths.length), widths), point));
                var dx = uniformGradient(widths, key, old[1], !loop);
                float loss = 0;
                for (int i = 0; i < values.length; i++) loss += dx[i] * values[i];
                assertArrayEquals(new float[]{loss}, actual.getFirst().toFloatArray(), 3e-6f);
                assertArrayEquals(dx, actual.get(1).toFloatArray(), 1e-6f);
                assertArrayEquals(uniformGradient(new long[]{1, 3}, key, old[1], !loop), actual.getLast().toFloatArray(), 1e-6f);
                long consumed = 0;
                for (var width : widths) consumed += width;
                assertArrayEquals(new long[]{old[0], old[1] + consumed},
                        session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
        }
    }

    private static float[] uniformGradient(long[] widths, long key, long cursor, boolean reverse) {
        var gradient = new float[4];
        for (int step = 0; step < widths.length; step++) {
            var width = widths[reverse ? widths.length - 1 - step : step];
            for (int i = 0; i < width; i++) gradient[i] += (splitmix(key, cursor++) >>> 40) * 0x1p-24f;
        }
        return gradient;
    }

    private static float[] raggedGradient(int[] lengths, long cursor) {
        var gradient = new float[4];
        for (int step = lengths.length - 1; step >= 0; step--)
            for (int i = 0; i < lengths[step]; i++) if (splitmix(SEED, cursor++) < 0) gradient[i] += 2;
        return gradient;
    }

    private static NodeProto.Builder raggedGradient(String result, String lengths, String ratio) {
        return node("Gradient", result, "x", lengths, ratio, "training").setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(bytes("loss")))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(bytes("x")))
                .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                        .addStrings(bytes("lengths")).addStrings(bytes("ratio")).addStrings(bytes("training")));
    }

    private static ByteString bytes(String name) { return ByteString.copyFromUtf8(name); }

    private record Expected(float[] values, float[] gradient, long cursor) {}

    private static Expected expected(HostValue input, boolean active, boolean nested, long cursor) {
        var lanes = input.toFloatArray();
        var result = new float[lanes.length];
        var gradient = new float[lanes.length];
        int time = lanes.length / 2;
        for (int i = 0; i < time; i++) {
            boolean draw = active && (!nested || lanes[time - 1 - i] > 0);
            for (int c = 0; c < 2; c++) {
                int source = c * time + time - 1 - i;
                int output = c * time + i;
                if (draw && splitmix(SEED, cursor++) >= 0) continue;
                var gain = draw ? 2 : active ? -1 : 1;
                result[output] = lanes[source] * gain;
                gradient[source] = 2 * result[output] * gain;
            }
        }
        return new Expected(result, gradient, cursor);
    }

    private static AttributeProto.Builder branch(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(graph);
    }

    private static AttributeProto.Builder axis(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addInts(value);
    }

    private static NodeProto.Builder gradient(String output, String input, String ratio) {
        return node("Gradient", output, input, ratio, "training").setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(ByteString.copyFromUtf8("x")))
                .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                        .addStrings(ByteString.copyFromUtf8("ratio")).addStrings(ByteString.copyFromUtf8("training")));
    }

    private static boolean draws(List<StructuredGraph.Step> steps, String output) {
        var kernel = steps.stream().filter(StructuredGraph.Kernel.class::isInstance).map(StructuredGraph.Kernel.class::cast)
                .filter(step -> step.outputs().stream().anyMatch(port -> port.name().equals(output))).findFirst().orElseThrow();
        var pending = new ArrayDeque<Graph>();
        pending.add(kernel.graph().graph().graph());
        while (!pending.isEmpty()) for (var node : pending.removeLast().nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof StructuredOperation.DropoutWithMode
                        || p.operation() instanceof StructuredOperation.Dropout
                        || p.operation() instanceof StructuredOperation.RandomDraw
                        || p.operation() instanceof StructuredOperation.RandomUniform
                        || p.operation() instanceof StructuredOperation.RandomNormal -> { return true; }
                case GraphOperation.Scan scan -> pending.add(scan.body().graph());
                case GraphOperation.RuntimeLoop loop -> pending.add(loop.body().graph());
                case GraphOperation.RuntimeIf branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
                case GraphOperation.If branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
                default -> { }
            }
        }
        return false;
    }
}
