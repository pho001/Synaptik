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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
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

    @Test void structuredReverseScanUsesTheActualMasksAndKeepsReplacementDrawsLocal() throws Exception {
        var row = FLOAT.descriptor(Shape.of(2));
        var body = GraphProto.newBuilder().setName("sample").setDocString("Draw in traversal order")
                .addInput(valueInfo("sample", row))
                .addNode(node("Dropout", "kept", "sample", "ratio", "training").setName("draw_chunk")
                        .addAttribute(integer("seed", SEED)))
                .addOutput(valueInfo("kept", row));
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
                    var original = expected(example.getFirst(), active, before[1]);
                    assertEquals(example.getFirst().descriptor().shape(), result.get(0).descriptor().shape(), backend);
                    assertEquals(example.getFirst().descriptor().shape(), result.get(1).descriptor().shape(), backend);
                    assertEquals(example.getLast().descriptor().shape(), result.get(2).descriptor().shape(), backend);
                    assertArrayEquals(original[0], result.get(0).toFloatArray(), backend);
                    assertArrayEquals(original[1], result.get(1).toFloatArray(), backend);
                    assertArrayEquals(expected(example.getLast(), active, before[1])[1], result.get(2).toFloatArray(), backend);
                    long[] committed = {before[0], before[1] + (active ? original[0].length : 0)};
                    assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
                }
            }
            var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var enabled = HostValue.copyOf(OnnxTensor.BOOL.descriptor(SCALAR), new byte[]{1});
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(data, other, half, HostValue.floats(SCALAR, 1.5f), enabled)));
            assertArrayEquals(before, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    private static float[][] expected(HostValue input, boolean active, long start) {
        var lanes = input.toFloatArray();
        var result = new float[lanes.length];
        var gradient = new float[lanes.length];
        int time = lanes.length / 2;
        for (int i = 0; i < time; i++) for (int c = 0; c < 2; c++) {
            int source = c * time + time - 1 - i;
            int output = c * time + i;
            if (active && splitmix(SEED, start + 2L * i + c) >= 0) continue;
            var gain = active ? 2 : 1;
            result[output] = lanes[source] * gain;
            gradient[source] = 2 * result[output] * gain;
        }
        return new float[][]{result, gradient};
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
                        || p.operation() instanceof StructuredOperation.Dropout -> { return true; }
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
