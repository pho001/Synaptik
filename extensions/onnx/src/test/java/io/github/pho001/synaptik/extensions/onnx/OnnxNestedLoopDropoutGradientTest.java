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

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void variableInnerLoopUsesExecutedPrefixAfterNativeReopen(String backend) throws Exception {
        var model = loadNative(variableGraph());
        var derivative = model.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.Kernel.class::isInstance).map(StructuredGraph.Kernel.class::cast)
                .filter(kernel -> kernel.outputs().stream().anyMatch(port -> port.name().equals("dx"))).findFirst().orElseThrow();
        assertFalse(draws(derivative.graph().graph().graph()), "same-point derivative must use the recorded prefix");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var data = HostValue.floats(Shape.of(3, 3), 1, 2, 4, 8, 16, 32, 64, 128, 256);
            var cursor = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var args = List.of(data, HostValue.longs(SCALAR, 3), HostValue.longs(Shape.of(3), 0, 9, 2),
                    HostValue.longs(Shape.of(3), 0, 0, 9));
            var values = session.run(args);
            float[] gradient = new float[9];
            var source = data.toFloatArray();
            float total = 0;
            long next = cursor[1];
            for (int lane : new int[]{3, 6, 7}) {
                if (splitmix(SEED, next++) >= 0) continue;
                gradient[lane] = 2;
                total += 2 * source[lane];
            }
            assertArrayEquals(new float[]{total}, values.get(0).toFloatArray());
            assertArrayEquals(gradient, values.get(1).toFloatArray());
            assertArrayEquals(new long[]{cursor[0], next}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            var empty = session.run(List.of(data, HostValue.longs(SCALAR, 0), args.get(2), args.get(3)));
            assertArrayEquals(new float[]{0}, empty.getFirst().toFloatArray());
            assertArrayEquals(new float[9], empty.getLast().toFloatArray());
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(data, args.get(1), args.get(2),
                    HostValue.longs(Shape.of(3), 0, 8, 9))));
            assertArrayEquals(new long[]{cursor[0], next}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void publicFloatingHistoryKeepsItsDifferentiableBranch(String backend) throws Exception {
        var row = FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var scalar = FLOAT.descriptor(SCALAR);
        var flag = BOOL.descriptor(SCALAR);
        var count = LONG.descriptor(SCALAR);
        var sequence = new ValueType.Sequence(new ValueType.Tensor(row));
        var sample = GraphProto.newBuilder().setName("draw")
                .addInput(valueInfo("j", count)).addInput(valueInfo("draw_active", flag))
                .addNode(node("RandomUniform", "uniform")
                        .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(SEED))
                        .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS)))
                .addOutput(valueInfo("draw_active", flag)).addOutput(valueInfo("uniform", scalar));
        var drawn = GraphProto.newBuilder().setName("drawn")
                .addNode(node("Loop", "samples", "count", "enter").addAttribute(body(sample)))
                .addOutput(valueInfo("samples", row));
        var plain = GraphProto.newBuilder().setName("plain")
                .addNode(node("Identity", "unchanged", "x")).addOutput(valueInfo("unchanged", row));
        var outer = GraphProto.newBuilder().setName("append")
                .addInput(valueInfo("i", count)).addInput(valueInfo("active", flag)).addInput(OnnxValueTypes.port("prior", sequence))
                .addNode(node("Add", "count", "i", "one")).addNode(node("Equal", "choose_draw", "i", "zero"))
                .addNode(node("If", "item", "choose_draw")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(drawn))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(plain)))
                .addNode(node("SequenceInsert", "next", "prior", "item"))
                .addOutput(valueInfo("active", flag)).addOutput(OnnxValueTypes.port("next", sequence));
        var graph = GraphProto.newBuilder().setName("mixed_numeric_history")
                .addInput(valueInfo("x", row)).addInput(valueInfo("steps", count))
                .addInitializer(tensor("zero", LONG, SCALAR).addInt64Data(0)).addInitializer(tensor("one", LONG, SCALAR).addInt64Data(1))
                .addInitializer(tensor("enter", BOOL, SCALAR).addInt32Data(1))
                .addNode(node("SequenceEmpty", "initial").addAttribute(integer("dtype", FLOAT.number)))
                .addValueInfo(OnnxValueTypes.port("initial", sequence))
                .addNode(node("Loop", "history", "steps", "enter", "initial").addAttribute(body(outer)))
                .addNode(node("ConcatFromSequence", "flat", "history").addAttribute(integer("axis", 0)))
                .addNode(node("ReduceSum", "total", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x").setDomain(TRAINING)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(bytes("total")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(bytes("x"))))
                .addOutput(valueInfo("flat", row)).addOutput(valueInfo("dx", row));
        var model = loadNative(graph);
        var derivative = model.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.Kernel.class::isInstance).map(StructuredGraph.Kernel.class::cast)
                .filter(kernel -> kernel.outputs().stream().anyMatch(port -> port.name().equals("dx"))).findFirst().orElseThrow();
        assertFalse(draws(derivative.graph().graph().graph()), "same-point derivative must not redraw from the nested Loop");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var data = HostValue.floats(Shape.of(2), 3, 5);
            var cursor = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var results = session.run(List.of(data, HostValue.longs(SCALAR, 2)));
            var flat = results.getFirst().toFloatArray();
            assertEquals(3, flat.length);
            assertTrue(flat[0] >= 0 && flat[0] < 1);
            assertArrayEquals(new float[]{3, 5}, new float[]{flat[1], flat[2]});
            assertArrayEquals(new float[]{1, 1}, results.getLast().toFloatArray());
            assertArrayEquals(new long[]{cursor[0], cursor[1] + 1}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    private ModelArtifact loadNative(GraphProto.Builder graph) throws Exception {
        var wire = directory.resolve("nested-loop-source.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(wire, wire);
        var path = directory.resolve("nested-loop-reopened.synmodel");
        Artifacts.save(path, Onnx.read(wire));
        return Artifacts.load(path);
    }

    private static GraphProto.Builder variableGraph() {
        var scalar = FLOAT.descriptor(SCALAR);
        var flag = BOOL.descriptor(SCALAR);
        var count = LONG.descriptor(SCALAR);
        var history = new ValueType.Sequence(new ValueType.Tensor(scalar));
        var inner = GraphProto.newBuilder().setName("stopping_inner")
                .addInput(valueInfo("j", count)).addInput(valueInfo("inner_active", flag)).addInput(valueInfo("carry", scalar))
                .addNode(node("Gather", "element", "chunk", "j"))
                .addNode(node("Dropout", "drawn", "element", "", "enter").addAttribute(integer("seed", SEED)))
                .addNode(node("Add", "subtotal", "carry", "drawn"))
                .addNode(node("Less", "again", "j", "stop"))
                .addOutput(valueInfo("again", flag)).addOutput(valueInfo("subtotal", scalar));
        var outer = GraphProto.newBuilder().setName("variable_outer")
                .addInput(valueInfo("i", count)).addInput(valueInfo("outer_active", flag)).addInput(OnnxValueTypes.port("prior", history))
                .addNode(node("Gather", "chunk", "x", "i"))
                .addNode(node("Gather", "limit", "limits", "i")).addNode(node("Gather", "stop", "stops", "i"))
                .addNode(node("Loop", "sum", "limit", "enter", "zero").addAttribute(body(inner)))
                .addNode(node("SequenceInsert", "collected", "prior", "sum"))
                .addOutput(valueInfo("outer_active", flag)).addOutput(OnnxValueTypes.port("collected", history));
        return GraphProto.newBuilder().setName("variable_nested_loop")
                .addInput(valueInfo("x", FLOAT.descriptor(STREAM))).addInput(valueInfo("steps", count))
                .addInput(valueInfo("limits", LONG.descriptor(Shape.of(3)))).addInput(valueInfo("stops", LONG.descriptor(Shape.of(3))))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0)).addInitializer(tensor("enter", BOOL, SCALAR).addInt32Data(1))
                .addNode(node("SequenceConstruct", "initial", "zero"))
                .addNode(node("Loop", "history", "steps", "enter", "initial").addAttribute(body(outer)))
                .addNode(node("ConcatFromSequence", "flat", "history").addAttribute(integer("axis", 0)).addAttribute(integer("new_axis", 1)))
                .addNode(node("ReduceSum", "total", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x").setDomain(TRAINING)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(bytes("total")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(bytes("x"))))
                .addOutput(valueInfo("total", scalar)).addOutput(valueInfo("dx", FLOAT.descriptor(STREAM)));
    }

    private static boolean draws(Graph graph) {
        var pending = new ArrayDeque<Graph>();
        pending.push(graph);
        while (!pending.isEmpty()) for (var node : pending.pop().nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof StructuredOperation.DropoutWithMode
                        || p.operation() instanceof StructuredOperation.Dropout
                        || p.operation() instanceof StructuredOperation.RandomDraw
                        || p.operation() instanceof StructuredOperation.RandomUniform
                        || p.operation() instanceof StructuredOperation.RandomNormal -> { return true; }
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
