package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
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
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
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

class OnnxNestedLoopDropoutGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final OnnxTensor LONG = OnnxTensor.INT64;
    private static final OnnxTensor BOOL = OnnxTensor.BOOL;
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape CHUNK = Shape.of(3);
    private static final Shape STREAM = Shape.ofDimensions(OnnxValueTypes.unknown(), new StaticDimension(3));
    private static final long SEED = 23;
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void fixedInnerLoopUsesExecutedMasksAndRejectsMismatchedHistory(boolean outerLoop) throws Exception {
        var wire = directory.resolve("nested-loop.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph(outerLoop))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(wire, wire);
        var model = Onnx.read(wire);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        var derivative = steps.stream().filter(StructuredGraph.Kernel.class::isInstance).map(StructuredGraph.Kernel.class::cast)
                .filter(kernel -> kernel.outputs().stream().anyMatch(port -> port.name().equals("dx"))).findFirst().orElseThrow();
        assertFalse(draws(derivative.graph().graph().graph()), "same-point derivative must not execute a draw");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var data = HostValue.floats(Shape.of(2, 3), 1, 2, 4, 8, 16, 32);
            var cursor = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var mismatch = assertThrows(IllegalArgumentException.class, () -> session.run(inputs(data, 2, 2, outerLoop)), backend);
            assertTrue(mismatch.getMessage().matches("Inference value chunk_mask has type .*shape=Shape\\[2\\].*; expected .*shape=Shape\\[3\\].*"),
                    mismatch::getMessage);
            assertArrayEquals(cursor, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            var values = session.run(inputs(data, 3, 2, outerLoop));
            var source = data.toFloatArray();
            var expected = new byte[source.length];
            var gradient = new float[source.length];
            float sum = 0;
            for (int step = 0; step < 2; step++) for (int i = 0; i < 3; i++) {
                int index = (outerLoop ? step : 1 - step) * 3 + i;
                if (splitmix(SEED, cursor[1]++) >= 0) continue;
                expected[step * 3 + i] = 1;
                gradient[index] = 6;
                sum += 3 * source[index];
            }
            for (int i = 0; i < gradient.length; i++) gradient[i] *= sum;
            assertArrayEquals(new float[]{sum}, values.get(0).toFloatArray(), backend);
            assertArrayEquals(expected, values.get(1).toByteArray(), backend);
            assertEquals(Shape.of(2, 3), values.get(2).descriptor().shape(), backend);
            assertArrayEquals(gradient, values.get(2).toFloatArray(), 0f, backend);
            assertArrayEquals(cursor, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);

            var empty = HostValue.floats(Shape.of(0, 3));
            var zero = session.run(inputs(empty, 3, 0, outerLoop));
            assertArrayEquals(new float[]{0}, zero.get(0).toFloatArray(), backend);
            assertEquals(empty.descriptor().shape(), zero.get(1).descriptor().shape(), backend);
            assertEquals(empty.descriptor().shape(), zero.get(2).descriptor().shape(), backend);
            assertArrayEquals(cursor, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    private static boolean draws(Graph graph) {
        var pending = new ArrayDeque<Graph>();
        pending.push(graph);
        while (!pending.isEmpty()) for (var node : pending.pop().nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof StructuredOperation.DropoutWithMode
                        || p.operation() instanceof StructuredOperation.Dropout -> { return true; }
                case GraphOperation.Scan scan -> pending.push(scan.body().graph());
                case GraphOperation.RuntimeLoop loop -> pending.push(loop.body().graph());
                case GraphOperation.RuntimeIf branch -> { pending.push(branch.whenTrue().graph()); pending.push(branch.whenFalse().graph()); }
                case GraphOperation.If branch -> { pending.push(branch.whenTrue().graph()); pending.push(branch.whenFalse().graph()); }
                default -> { }
            }
        }
        return false;
    }

    private static List<HostValue> inputs(HostValue data, long innerCount, long outerCount, boolean outerLoop) {
        var inputs = new ArrayList<>(List.of(data, HostValue.longs(SCALAR, innerCount), HostValue.floats(SCALAR, .5f),
                HostValue.copyOf(BOOL.descriptor(SCALAR), new byte[]{1})));
        if (outerLoop) inputs.add(HostValue.longs(SCALAR, outerCount));
        return inputs;
    }

    private static GraphProto.Builder graph(boolean outerLoop) {
        var inner = GraphProto.newBuilder().setName("sample").setDocString("Record executed inner Loop masks")
                .addInput(valueInfo("iteration", LONG.descriptor(SCALAR))).addInput(valueInfo("continue", BOOL.descriptor(SCALAR)))
                .addInput(valueInfo("running", FLOAT.descriptor(SCALAR)))
                .addNode(node("Gather", "element", "chunk", "iteration"))
                .addNode(node("Dropout", "kept", "element", "ratio", "training").addOutput("keep").addAttribute(integer("seed", SEED)))
                .addNode(node("Add", "next", "running", "kept"))
                .addOutput(valueInfo("continue", BOOL.descriptor(SCALAR))).addOutput(valueInfo("next", FLOAT.descriptor(SCALAR)))
                .addOutput(valueInfo("keep", BOOL.descriptor(SCALAR)));
        var outer = GraphProto.newBuilder().setName("chunk");
        if (outerLoop) outer.addInput(valueInfo("outer_index", LONG.descriptor(SCALAR)))
                .addInput(valueInfo("outer_continue", BOOL.descriptor(SCALAR))).addOutput(valueInfo("outer_continue", BOOL.descriptor(SCALAR)));
        outer.addInput(valueInfo("sum", FLOAT.descriptor(SCALAR)));
        if (outerLoop) outer.addNode(node("Gather", "chunk", "x", "outer_index"));
        else outer.addInput(valueInfo("chunk", FLOAT.descriptor(CHUNK)));
        outer.addNode(node("Loop", "chunk_sum", "inner_steps", "", "sum").addOutput("chunk_mask").addAttribute(body(inner)))
                .addNode(node("Cast", "mask_weights", "chunk_mask").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "masked_chunk", "chunk", "mask_weights"))
                .addNode(node("ReduceSum", "masked_sum", "masked_chunk").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "weighted_sum", "chunk_sum", "masked_sum"))
                .addOutput(valueInfo("weighted_sum", FLOAT.descriptor(SCALAR))).addOutput(valueInfo("chunk_mask", BOOL.descriptor(CHUNK)));
        var graph = GraphProto.newBuilder().setName("nested_loop_dropout")
                .addInput(valueInfo("x", FLOAT.descriptor(STREAM))).addInput(valueInfo("inner_steps", LONG.descriptor(SCALAR)))
                .addInput(valueInfo("ratio", FLOAT.descriptor(SCALAR))).addInput(valueInfo("training", BOOL.descriptor(SCALAR)))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0));
        if (outerLoop) graph.addInput(valueInfo("outer_steps", LONG.descriptor(SCALAR)))
                .addNode(node("Loop", "final_sum", "outer_steps", "", "zero").addOutput("history").addAttribute(body(outer)));
        else graph.addNode(node("Scan", "final_sum", "zero", "x").addOutput("history")
                .addAttribute(integer("num_scan_inputs", 1)).addAttribute(body(outer))
                .addAttribute(AttributeProto.newBuilder().setName("scan_input_directions").setType(AttributeType.INTS).addInts(1)));
        return graph.addNode(node("Mul", "loss", "final_sum", "final_sum"))
                .addNode(node("Gradient", "dx", "x", "ratio", "training").setDomain(TRAINING)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(bytes("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(bytes("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(bytes("ratio")).addStrings(bytes("training"))))
                .addOutput(valueInfo("final_sum", FLOAT.descriptor(SCALAR))).addOutput(valueInfo("history", BOOL.descriptor(STREAM)))
                .addOutput(valueInfo("dx", FLOAT.descriptor(STREAM)));
    }

    private static AttributeProto.Builder body(GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(graph);
    }

    private static ByteString bytes(String name) {
        return ByteString.copyFromUtf8(name);
    }
}
