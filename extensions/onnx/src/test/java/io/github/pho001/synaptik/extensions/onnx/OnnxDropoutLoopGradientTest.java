package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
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
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.IntFunction;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static io.github.pho001.synaptik.extensions.onnx.OnnxStructuredGradientTest.splitmix;
import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxDropoutLoopGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final Shape SCALAR = Shape.scalar();
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final OnnxTensor INT = OnnxTensor.INT64;
    private static final OnnxTensor BOOL = OnnxTensor.BOOL;
    private static final float POINT = 3.25f;
    private static final long SEED = 28;

    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void nativeGradientUsesTheExecutedLoopMasksAndCommitsOnlyForwardDraws(String backend) throws IOException {
        var source = writeSource();
        assertDoesNotThrow(() -> OnnxConformance.checkPortableRoundTrip(source, source), "standard source checker");
        checkExecution("native", loadNative(source), backend);
    }

    @Test void standardExportAndReimportPreserveTheStochasticGradient() throws IOException {
        var source = writeSource();
        var model = loadNative(source);
        var exported = directory.resolve("exported.onnx");
        assertDoesNotThrow(() -> Onnx.write(exported, model), "standard export of the stochastic gradient");
        assertDoesNotThrow(() -> OnnxConformance.checkPortableRoundTrip(source, exported), "standard export checker");
        var reimported = assertDoesNotThrow(() -> Onnx.read(exported), "reimport of standard export");
        assertAll(() -> checkExecution("reimported", reimported, "xla"),
                () -> checkExecution("reimported", reimported, "iree"));
    }

    @Test void replacementGradientFollowsTheSelectedDropoutInsideASequenceLoop() throws IOException {
        var source = writeConditionalSource(ConditionalGradient.REPLACEMENT);
        OnnxConformance.checkPortableRoundTrip(source, source);
        var model = loadNative(source);
        var named = model.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.Annotated.class::isInstance).map(StructuredGraph.Annotated.class::cast)
                .filter(step -> step.operation() instanceof StructuredGraph.Loop).findFirst().orElseThrow();
        assertEquals("selected_dropout", named.descriptions().nodes().get(0).name());
        assertAll(() -> checkConditionalGradient(model, "xla"), () -> checkConditionalGradient(model, "iree"));

        var exported = directory.resolve("conditional-export.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(exported, model));
        assertTrue(refusal.getMessage().contains("Private RNG"), refusal::getMessage);
        System.out.println("G1 standard export refused: " + refusal.getMessage());
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void nestedConditionalUsesForwardSelectionsAndMasksWithoutRedrawing(String backend) throws IOException {
        var source = writeConditionalSource(ConditionalGradient.NESTED);
        OnnxConformance.checkPortableRoundTrip(source, source);
        var model = loadNative(source);
        assertEquals(List.of("x", "steps", "flags", "point", "point_steps", "point_flags", "gate"),
                model.program().inputNames());
        assertEquals(List.of("loss", "dx", "point_dx", "retained"), model.program().outputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var initial = session.snapshot();
            // The one-element gate deliberately cannot be indexed at iteration 1,
            // where the outer condition is false. The replacement executes zero steps.
            checkNestedResult(session.run(nestedInputs(0, (byte) 1)), 0, true, false, rng(initial, backend)[1]);
            var before = session.snapshot();
            var point = nestedInputs(2, (byte) 1, (byte) 1);
            var expected = session.run(point);
            checkNestedResult(expected, 2, true, true, rng(before, backend)[1]);
            assertArrayEquals(new long[]{rng(before, backend)[0], rng(before, backend)[1] + 1}, rng(session.snapshot(), backend));
            session.restore(before);
            var repeated = session.run(point);
            for (int i = 0; i < 3; i++) assertArrayEquals(expected.get(i).toFloatArray(), repeated.get(i).toFloatArray());

            for (boolean forwardDraw : List.of(true, false)) {
                var cursor = rng(session.snapshot(), backend);
                var result = session.run(nestedInputs(2, (byte) (forwardDraw ? 1 : 0), (byte) (forwardDraw ? 0 : 1)));
                checkNestedResult(result, 2, forwardDraw, !forwardDraw, cursor[1]);
                assertArrayEquals(new long[]{cursor[0], cursor[1] + (forwardDraw ? 1 : 0)}, rng(session.snapshot(), backend));
            }
            var cursor = rng(session.snapshot(), backend);
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> session.run(nestedInputs(3, (byte) 1, (byte) 1)));
            assertEquals("Index is outside its data axis", failure.getMessage());
            assertArrayEquals(cursor, rng(session.snapshot(), backend));

            assertArrayEquals(new int[]{1, 2}, measureConditionalDraws(model, runtime,
                    sample -> nestedInputs(2L * sample, (byte) 1, (byte) 1)));
        }
        var failure = assertThrows(IOException.class, () -> Onnx.write(directory.resolve("nested-export.onnx"), model));
        assertTrue(failure.getMessage().contains("Private RNG"), failure::getMessage);
    }

    @ParameterizedTest
    @CsvSource({"xla, false", "iree, false", "xla, true", "iree, true"})
    void variableLoopMaskRowsUseTheForwardDrawButReplacementUsesItsEntry(String backend, boolean conditional) throws IOException {
        var source = writeVariableSource(conditional);
        OnnxConformance.checkPortableRoundTrip(source, source);
        var model = loadNative(source);
        var forwardRows = List.of(HostValue.floats(Shape.of(1, 4), 1, 2, 3, 5),
                HostValue.floats(Shape.of(2, 2), 7, 11, 13, 17), HostValue.floats(Shape.of(0, 2)),
                HostValue.floats(Shape.of(3, 1), 19, 23, 29));
        var replacementRows = List.of(HostValue.floats(Shape.of(2, 1), 2, 3),
                HostValue.floats(Shape.of(0, 3)), HostValue.floats(Shape.of(1, 3), 5, 7, 11));
        var forwardPoint = raggedPoint(forwardRows);
        var replacementPoint = raggedPoint(replacementRows);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            for (long[] limits : new long[][]{{0, 0}, {0, 3}, {9, 0}, {9, 3}}) {
                var before = rng(session.snapshot(), backend);
                var result = session.run(variableInputs(forwardPoint, replacementPoint, limits[0], limits[1]));
                int executed = limits[0] == 0 ? 0 : 4;
                float forward = weightedKeeps(forwardRows, executed, before[1], conditional);
                float replacement = weightedKeeps(replacementRows, (int) limits[1], before[1], conditional);
                assertArrayEquals(new float[]{9 * forward}, result.get(0).toFloatArray(), backend);
                assertArrayEquals(new float[]{6 * forward}, result.get(1).toFloatArray(), backend);
                assertArrayEquals(new float[]{14 * replacement}, result.get(2).toFloatArray(), backend);
                long draws = forwardRows.subList(0, executed).stream().filter(row -> drawsMask(row, conditional))
                        .mapToLong(row -> row.descriptor().shape().elementCount()).sum();
                assertArrayEquals(new long[]{before[0], before[1] + draws}, rng(session.snapshot(), backend));
            }
            var before = rng(session.snapshot(), backend);
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(variableInputs(forwardPoint, replacementPoint, 9, 4)));
            assertArrayEquals(before, rng(session.snapshot(), backend), backend + " failed replacement rolls back the forward draw");
            assertArrayEquals(new int[]{1, 2}, measureConditionalDraws(model, runtime,
                    sample -> variableInputs(forwardPoint, replacementPoint, 9, 3L * sample)));
        }
    }

    private static final Shape RAGGED_PAYLOAD = Shape.of(4, 4);
    private static final Shape RAGGED_SHAPES = Shape.of(4, 2);

    private record RaggedPoint(HostValue payload, HostValue shapes) {}

    private static RaggedPoint raggedPoint(List<HostValue> rows) {
        var payload = new float[16];
        var shapes = new long[8];
        for (int i = 0; i < 4; i++) {
            if (i >= rows.size()) {
                // Any missing row is intentionally malformed: five requested elements, four available.
                shapes[2 * i] = 5;
                shapes[2 * i + 1] = 1;
                continue;
            }
            var row = rows.get(i);
            var lanes = row.toFloatArray();
            System.arraycopy(lanes, 0, payload, 4 * i, lanes.length);
            var shape = row.descriptor().shape().toLongArray();
            shapes[2 * i] = shape[0];
            shapes[2 * i + 1] = shape[1];
        }
        return new RaggedPoint(HostValue.floats(RAGGED_PAYLOAD, payload), HostValue.longs(RAGGED_SHAPES, shapes));
    }

    private static List<HostValue> variableInputs(RaggedPoint forward, RaggedPoint replacement, long steps, long pointSteps) {
        return List.of(HostValue.floats(SCALAR, 3), HostValue.longs(SCALAR, steps), forward.payload(), forward.shapes(),
                HostValue.floats(SCALAR, 7), HostValue.longs(SCALAR, pointSteps), replacement.payload(), replacement.shapes());
    }

    private static boolean drawsMask(HostValue row, boolean conditional) {
        return !conditional || row.descriptor().shape().toLongArray()[1] > 1;
    }

    private static float weightedKeeps(List<HostValue> rows, int steps, long cursor, boolean conditional) {
        float total = 0;
        for (int i = 0; i < steps; i++) {
            var row = rows.get(i);
            boolean draws = drawsMask(row, conditional);
            for (float value : row.toFloatArray()) {
                if (!draws) total += value;
                else if (splitmix(SEED, cursor++) < 0) total += 2 * value;
            }
        }
        return total;
    }

    private Path writeVariableSource(boolean conditional) throws IOException {
        var scalar = FLOAT.descriptor(SCALAR);
        var index = INT.descriptor(SCALAR);
        var condition = BOOL.descriptor(SCALAR);
        var sums = new ValueType.Sequence(new ValueType.Tensor(scalar));
        var body = GraphProto.newBuilder().setName("ragged_dropout_body")
                .addInput(valueInfo("i", index))
                .addInput(valueInfo("active", condition))
                .addInput(OnnxValueTypes.port("history", sums))
                .addNode(node("Gather", "row_payload", "payload", "i"))
                .addNode(node("Gather", "row_shape", "shapes", "i"))
                .addNode(node("ReduceProd", "row_size", "row_shape"))
                .addNode(node("Slice", "row_flat", "row_payload", "start", "row_size"))
                .addNode(node("Reshape", "row", "row_flat", "row_shape").addAttribute(integer("allowzero", 1)))
                .addNode(node("Mul", "weighted", "row", "scale"));
        var draw = node("Dropout", "drawn", "weighted", "", "enter").addAttribute(integer("seed", SEED));
        if (conditional) {
            var active = GraphProto.newBuilder().setName("active_mask").addNode(draw)
                    .addNode(node("ReduceSum", "drawn_sum", "drawn").addAttribute(integer("keepdims", 0)))
                    .addOutput(valueInfo("drawn_sum", scalar));
            var inactive = GraphProto.newBuilder().setName("inactive_mask")
                    .addNode(node("ReduceSum", "plain_sum", "weighted").addAttribute(integer("keepdims", 0)))
                    .addOutput(valueInfo("plain_sum", scalar));
            body.addInitializer(tensor("width_axis", INT, SCALAR).addInt64Data(1))
                    .addNode(node("Gather", "width", "row_shape", "width_axis"))
                    .addNode(node("Greater", "take_draw", "width", "width_axis"))
                    .addNode(node("If", "sum", "take_draw").addAttribute(branch("then_branch", active))
                            .addAttribute(branch("else_branch", inactive)));
        } else {
            body.addNode(draw).addNode(node("ReduceSum", "sum", "drawn").addAttribute(integer("keepdims", 0)));
        }
        body.addNode(node("SequenceInsert", "next", "history", "sum"))
                .addNode(node("Less", "again", "i", "last"))
                .addOutput(valueInfo("again", condition)).addOutput(OnnxValueTypes.port("next", sums));
        var graph = GraphProto.newBuilder().setName("ragged_dropout_gradient")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("steps", index))
                .addInput(valueInfo("payload", FLOAT.descriptor(RAGGED_PAYLOAD))).addInput(valueInfo("shapes", INT.descriptor(RAGGED_SHAPES)))
                .addInput(valueInfo("point", scalar)).addInput(valueInfo("point_steps", index))
                .addInput(valueInfo("point_payload", FLOAT.descriptor(RAGGED_PAYLOAD)))
                .addInput(valueInfo("point_shapes", INT.descriptor(RAGGED_SHAPES)))
                .addInitializer(tensor("enter", BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0))
                .addInitializer(tensor("start", INT, Shape.of(1)).addInt64Data(0))
                .addInitializer(tensor("last", INT, SCALAR).addInt64Data(3))
                .addNode(node("Mul", "scale", "x", "x"))
                .addNode(node("SequenceConstruct", "initial", "zero"))
                .addNode(node("Loop", "sums", "steps", "enter", "initial").addAttribute(branch("body", body)))
                .addNode(node("ConcatFromSequence", "flat", "sums")
                        .addAttribute(integer("axis", 0)).addAttribute(integer("new_axis", 1)))
                .addNode(node("ReduceSum", "loss", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(variableGradient("dx", "x", "steps", "payload", "shapes"))
                .addNode(variableGradient("point_dx", "point", "point_steps", "point_payload", "point_shapes"))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar)).addOutput(valueInfo("point_dx", scalar));
        return Files.write(directory.resolve("ragged-loop.onnx"), ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
    }

    private static NodeProto.Builder variableGradient(String result, String point, String steps, String payload, String shapes) {
        return node("Gradient", result, point, steps, payload, shapes).setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                        .addStrings(ByteString.copyFromUtf8("x")))
                .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                        .addStrings(ByteString.copyFromUtf8("steps")).addStrings(ByteString.copyFromUtf8("payload"))
                        .addStrings(ByteString.copyFromUtf8("shapes")));
    }

    private static List<HostValue> nestedInputs(long steps, byte... gate) {
        var inputs = new ArrayList<>(conditionalInputs(steps));
        inputs.add(HostValue.copyOf(BOOL.descriptor(Shape.of(gate.length)), gate));
        return inputs;
    }

    private static void checkNestedResult(List<HostValue> values, long steps, boolean forwardDraw,
                                          boolean changedDraw, long cursor) {
        float gain = splitmix(SEED, cursor) < 0 ? 2 : 0;
        float forward = 3 + (forwardDraw ? gain : 1);
        assertArrayEquals(new float[]{3 * forward}, values.get(0).toFloatArray());
        assertArrayEquals(new float[]{forward}, values.get(1).toFloatArray());
        assertArrayEquals(new float[]{steps == 0 ? 1 : 2 + 2 * (changedDraw ? gain : 1)}, values.get(2).toFloatArray());
    }

    @Test void gradientAtAnIntermediateCutDoesNotRetainLoopHistories() throws IOException {
        var model = loadNative(writeConditionalSource(ConditionalGradient.INTERMEDIATE_CUT));
        var loop = model.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.Loop.class::isInstance).map(StructuredGraph.Loop.class::cast).findFirst().orElseThrow();
        assertEquals(List.of("samples"), loop.outputs().stream().map(StructuredGraph.Port::name).toList());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var values = session.run(conditionalInputs(2));
            assertArrayEquals(new float[]{1, 1, 1}, values.get(1).toFloatArray());
            assertEquals(1L, rng(session.snapshot(), "cut gradient")[1]);
        }
    }

    @Test void gradientDoesNotRetainTheTapeOfALoopUsedOnlyForTheTripCount() throws IOException {
        var model = loadNative(writeConditionalSource(ConditionalGradient.TRIP_COUNT));
        var loops = model.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.Loop.class::isInstance).map(StructuredGraph.Loop.class::cast).toList();
        assertEquals(List.of("adjusted_steps"), loops.getFirst().outputs().stream().map(StructuredGraph.Port::name).toList());
        // The second loop still records its observations and supplies the same-point derivative.
        assertEquals(3, loops.get(1).outputs().size());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var before = rng(session.snapshot(), "two loops");
            var values = session.run(conditionalInputs(2));
            float drop = splitmix(SEED, before[1] + 1) < 0 ? 2 : 0;
            assertArrayEquals(new float[]{3 + drop}, values.get(1).toFloatArray());
            assertArrayEquals(new long[]{before[0], before[1] + 2}, rng(session.snapshot(), "two loops"));
        }
    }

    @Test void gradientDoesNotRetainTheMaskOfAnUnusedDropoutInTheSameLoop() throws IOException {
        var model = loadNative(writeConditionalSource(ConditionalGradient.UNUSED_MASK));
        var loop = model.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.Loop.class::isInstance).map(StructuredGraph.Loop.class::cast).findFirst().orElseThrow();
        var retainedMasks = loop.outputs().stream().map(StructuredGraph.Port::type)
                .filter(ValueType.Tensor.class::isInstance).map(ValueType.Tensor.class::cast)
                .map(type -> type.descriptor().shape()).filter(shape -> shape.rank() == 2).toList();
        assertEquals(1, retainedMasks.size());
        var offTarget = loop.body().steps().stream().filter(StructuredGraph.If.class::isInstance)
                .map(StructuredGraph.If.class::cast).filter(branch -> branch.outputs().getFirst().name().equals("unused"))
                .findFirst().orElseThrow();
        for (var arm : List.of(offTarget.whenTrue(), offTarget.whenFalse())) {
            assertFalse(arm.steps().stream().flatMap(step -> step.outputs().stream())
                    .anyMatch(port -> port.type().equals(new ValueType.Tensor(BOOL.descriptor(Shape.of(4))))));
        }
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var before = rng(session.snapshot(), "off-target dropout");
            var values = session.run(conditionalInputs(2));
            float drop = splitmix(SEED, before[1] + 4) < 0 ? 2 : 0;
            assertArrayEquals(new float[]{3 + drop}, values.get(1).toFloatArray());
            assertArrayEquals(new long[]{before[0], before[1] + 5}, rng(session.snapshot(), "off-target dropout"));
        }
    }

    @Test void gradientDoesNotRedrawAfterAnIndependentStochasticLoop() throws IOException {
        var model = loadNative(writeConditionalSource(ConditionalGradient.INDEPENDENT_LOOP));
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                assertArrayEquals(new int[]{2, 2}, measureConditionalDraws(model, runtime), backend);
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var before = rng(session.snapshot(), backend);
                    var values = session.run(conditionalInputs(2));
                    float drop = splitmix(SEED, before[1] + 1) < 0 ? 2 : 0;
                    assertArrayEquals(new float[]{3 + drop}, values.get(1).toFloatArray());
                    assertArrayEquals(new long[]{3}, values.get(3).toLongArray());
                    assertArrayEquals(new long[]{before[0], before[1] + 2}, rng(session.snapshot(), backend));
                }
            }
        }
    }

    @Test void gradientRetainsOnlyTheLiveMaskWhenTwoDrawsShareAKernel() throws IOException {
        var model = loadNative(writeConditionalSource(ConditionalGradient.SHARED_KERNEL));
        var loop = model.program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.Loop.class::isInstance).map(StructuredGraph.Loop.class::cast).findFirst().orElseThrow();
        var branch = loop.body().steps().stream().filter(StructuredGraph.If.class::isInstance)
                .map(StructuredGraph.If.class::cast).findFirst().orElseThrow();
        var kernel = branch.whenTrue().steps().stream().filter(StructuredGraph.Kernel.class::isInstance)
                .map(StructuredGraph.Kernel.class::cast).filter(step -> step.graph().graph().graph().nodes().stream()
                        .filter(node -> node.operation() instanceof GraphOperation.Primitive primitive
                                && primitive.operation() instanceof StructuredOperation.DropoutWithMode).count() == 2)
                .findFirst().orElseThrow();
        assertTrue(kernel.outputs().stream().noneMatch(port -> port.type().equals(new ValueType.Tensor(BOOL.descriptor(Shape.of(4))))));
        assertEquals(2, branch.outputs().size()); // The data and its only live mask.
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var before = rng(session.snapshot(), "shared kernel");
            var values = session.run(conditionalInputs(2));
            float drop = splitmix(SEED, before[1] + 4) < 0 ? 2 : 0;
            assertArrayEquals(new float[]{3 + drop}, values.get(1).toFloatArray());
            assertArrayEquals(new long[]{before[0], before[1] + 5}, rng(session.snapshot(), "shared kernel"));
        }
    }

    private static List<HostValue> conditionalInputs(long steps) {
        var vector = Shape.of(1);
        var flags = BOOL.descriptor(Shape.of(2));
        return List.of(HostValue.floats(vector, 3), HostValue.longs(SCALAR, 2), HostValue.copyOf(flags, new byte[]{1, 0}),
                HostValue.floats(vector, 7), HostValue.longs(SCALAR, steps), HostValue.copyOf(flags, new byte[]{0, 1}));
    }

    private static void checkConditionalGradient(ModelArtifact model, String backend) {
        var vector = Shape.of(1);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).compileInference()) {
            // Advance through both kept and dropped draws. The zero-trip replacement still sees the initial member.
            for (long steps : new long[]{2, 0, 2, 2}) {
                var before = rng(session.snapshot(), backend);
                boolean kept = splitmix(SEED, before[1]) < 0;
                float drop = kept ? 2 : 0;
                var results = session.run(conditionalInputs(steps));
                assertEquals(FLOAT.descriptor(SCALAR), results.get(0).descriptor(), backend);
                assertArrayEquals(new float[]{3 * (3 + drop)}, results.get(0).toFloatArray(), 0, backend + " loss");
                assertEquals(FLOAT.descriptor(vector), results.get(1).descriptor(), backend);
                assertArrayEquals(new float[]{3 + drop}, results.get(1).toFloatArray(), 0, backend + " forward gradient");
                assertEquals(FLOAT.descriptor(vector), results.get(2).descriptor(), backend);
                assertArrayEquals(new float[]{steps == 0 ? 1 : 2 + 2 * drop}, results.get(2).toFloatArray(), 0,
                        backend + " replacement gradient");
                assertEquals(BOOL.descriptor(Shape.of(3)), results.get(3).descriptor(), backend);
                assertArrayEquals(new byte[]{1, (byte) (kept ? 1 : 0), 1}, results.get(3).toByteArray(),
                        backend + " initial, dropped, and skipped members");
                assertArrayEquals(new long[]{before[0], before[1] + 1}, rng(session.snapshot(), backend), backend);
            }
            var before = rng(session.snapshot(), backend);
            // The replacement draws at iteration 1, then indexes past its flags at iteration 2.
            var failure = assertThrows(IllegalArgumentException.class, () -> session.run(conditionalInputs(3)), backend);
            assertEquals("Index is outside its data axis", failure.getMessage(), backend);
            assertArrayEquals(before, rng(session.snapshot(), backend), backend + " failed replacement rolls back the forward draw");

            var counts = measureConditionalDraws(model, runtime);
            assertArrayEquals(new int[]{1, 2}, counts, backend
                    + " draws: forward + same-point derivative, then forward + same-point + replacement");
        }
    }

    private static int[] measureConditionalDraws(ModelArtifact model, DeviceRuntime runtime) {
        return measureConditionalDraws(model, runtime, sample -> conditionalInputs(2L * sample));
    }

    private static int[] measureConditionalDraws(ModelArtifact model, DeviceRuntime runtime,
                                                   IntFunction<List<HostValue>> inputs) {
        var graph = model.program().structuredInference().orElseThrow();
        var counts = new int[2];
        for (int site = 0; ; site++) {
            var probe = new DrawProbe(site);
            var root = probe.block(graph.root());
            if (!probe.installed) return counts;
            var instrumented = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, graph.schema())),
                    model.state(), model.storedValues());
            for (int test = 0; test < counts.length; test++) {
                try (var session = Execution.on(runtime).load(instrumented).compileInference()) {
                    try {
                        session.run(inputs.apply(test));
                    } catch (IllegalArgumentException failure) {
                        // Only the native check inserted at this site's state transition can report this error.
                        assertEquals("OneHot index is outside depth", failure.getMessage(), "draw probe " + site);
                        counts[test]++;
                    }
                }
            }
        }
    }

    /**
     * Counts native probe hits, not graph nodes or session commits. Each replay uses the same
     * entry cursor and probes just one site, so a first-error ABI cannot hide another site.
     * A site is counted when any of its iterations advances, not once per iteration.
     */
    private static final class DrawProbe {
        private int remaining;
        private boolean installed;

        DrawProbe(int site) { remaining = site; }

        StructuredGraph.Block block(StructuredGraph.Block block) {
            var steps = block.steps().stream().map(this::step).toList();
            return new StructuredGraph.Block(block.inputs(), steps, block.outputs(), block.description(), block.quantization());
        }

        private StructuredGraph.Step step(StructuredGraph.Step step) {
            if (installed) return step;
            return switch (step) {
                case StructuredGraph.Annotated annotation -> new StructuredGraph.Annotated(
                        step(annotation.operation()), annotation.descriptions(), annotation.ports());
                case StructuredGraph.If branch -> new StructuredGraph.If(branch.condition(), block(branch.whenTrue()),
                        block(branch.whenFalse()), branch.outputs());
                case StructuredGraph.Loop loop -> new StructuredGraph.Loop(loop.tripCount(), loop.condition(),
                        loop.initial(), block(loop.body()), loop.outputs());
                case StructuredGraph.Kernel kernel -> kernel(kernel);
                default -> step;
            };
        }

        private StructuredGraph.Kernel kernel(StructuredGraph.Kernel kernel) {
            var state = kernel.graph();
            var captured = state.graph();
            var graph = graph(captured.graph());
            if (graph == captured.graph()) return kernel;
            return new StructuredGraph.Kernel(kernel.inputs(), kernel.outputs(), new StatefulGraph(
                    new CapturedGraph(graph, captured.forwardOutputs(), captured.gradients()),
                    state.schema(), state.bindings(), state.forwardOutputCount()), kernel.dimensions(), kernel.stateNames());
        }

        private Graph graph(Graph graph) {
            if (installed) return graph;
            for (var node : graph.nodes()) {
                var previous = node.operation();
                boolean selected = previous instanceof GraphOperation.Primitive primitive
                        && (primitive.operation() instanceof StructuredOperation.DropoutWithMode
                            || primitive.operation() instanceof StructuredOperation.Dropout)
                        && remaining-- == 0;
                var operation = switch (previous) {
                    case GraphOperation.RuntimeIf branch -> new GraphOperation.RuntimeIf(
                            region(branch.whenTrue()), region(branch.whenFalse()));
                    case GraphOperation.If branch -> new GraphOperation.If(
                            region(branch.whenTrue()), region(branch.whenFalse()));
                    case GraphOperation.RuntimeLoop loop -> new GraphOperation.RuntimeLoop(
                            region(loop.body()), loop.carryCount(), loop.hasLimit(), loop.usesCondition());
                    case GraphOperation.While loop -> new GraphOperation.While(
                            region(loop.condition()), region(loop.body()), loop.carryCount());
                    default -> previous;
                };
                if (selected) {
                    installed = true;
                    return checkDraw(graph, node);
                }
                if (installed) {
                    var nodes = new ArrayList<>(graph.nodes());
                    nodes.set(node.id().value(), new GraphNode(node.id(), operation, node.inputs(), node.outputs()));
                    return new Graph(graph.values(), nodes, graph.inputs(), graph.outputs());
                }
            }
            return graph;
        }

        private GraphRegion region(GraphRegion region) {
            var graph = graph(region.graph());
            return graph == region.graph() ? region : new GraphRegion(graph, region.results(), region.residuals());
        }

        private static Graph checkDraw(Graph graph, GraphNode draw) {
            var nodes = new ArrayList<>(graph.nodes());
            var values = new ArrayList<>(graph.values());
            var scalar = INT.descriptor(SCALAR);
            var before = append(nodes, values, new IndexOperation.Select(0, 1), scalar, draw.inputs().getLast());
            var after = append(nodes, values, new IndexOperation.Select(0, 1), scalar, draw.outputs().getLast());
            var advance = append(nodes, values, new Operation.Sub(), scalar, after, before);
            // Index 0 is valid, 1 isn't. A backend reports the error only if this invocation advanced.
            append(nodes, values, new IndexOperation.OneHot(1), BOOL.descriptor(Shape.of(1)), advance);
            return new Graph(values, nodes, graph.inputs(), graph.outputs());
        }

        private static ValueId append(List<GraphNode> nodes, List<GraphValue> values, Operation operation,
                                      TensorDescriptor descriptor, ValueId... operands) {
            var result = new ValueId(values.size());
            values.add(new GraphValue(result, descriptor));
            nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Primitive(operation),
                    List.of(operands), List.of(result)));
            return result;
        }
    }

    private enum ConditionalGradient { REPLACEMENT, INTERMEDIATE_CUT, TRIP_COUNT, UNUSED_MASK, INDEPENDENT_LOOP, SHARED_KERNEL, NESTED }

    private Path writeConditionalSource(ConditionalGradient gradient) throws IOException {
        var vector = FLOAT.descriptor(Shape.of(1));
        var sequence = new ValueType.Sequence(new ValueType.Tensor(vector));
        var yes = GraphProto.newBuilder().setName("draw")
                .addNode(node("Dropout", "drawn", "x", "", "enter").addAttribute(integer("seed", SEED)))
                .addOutput(valueInfo("drawn", vector));
        if (gradient == ConditionalGradient.SHARED_KERNEL) {
            yes.addNode(0, node("Concat", "wide", "x", "x", "x", "x").addAttribute(integer("axis", 0)))
                    .addNode(1, node("Dropout", "unused_wide", "wide", "", "enter").addAttribute(integer("seed", SEED)));
        }
        var no = GraphProto.newBuilder().setName("skip")
                .addNode(node("Identity", "plain", "x")).addOutput(valueInfo("plain", vector));
        boolean nested = gradient == ConditionalGradient.NESTED;
        if (nested) {
            var skip = GraphProto.newBuilder().setName("skip_inner")
                    .addNode(node("Identity", "plain_inner", "x")).addOutput(valueInfo("plain_inner", vector));
            yes = GraphProto.newBuilder().setName("check_inner")
                    .addNode(node("Gather", "inner_gate", "gate", "i"))
                    .addNode(node("If", "inner_item", "inner_gate").setName("inner_draw")
                            .addAttribute(branch("then_branch", yes)).addAttribute(branch("else_branch", skip)))
                    .addOutput(valueInfo("inner_item", vector));
        }
        var body = GraphProto.newBuilder().setName("conditional_append")
                .addInput(valueInfo("i", INT.descriptor(SCALAR)))
                .addInput(valueInfo("keep_running", BOOL.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("history", sequence))
                .addNode(node("Gather", "draw_here", "flags", "i"))
                .addNode(node("If", "item", "draw_here").addAttribute(branch("then_branch", yes)).addAttribute(branch("else_branch", no)))
                .addNode(node("Cast", "zero_based", "i").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Add", "weight", "zero_based", "one"))
                .addNode(node("Mul", "weighted", "item", "weight"))
                .addNode(node("SequenceInsert", "next_history", "history", "weighted"))
                .addNode(node("Identity", "again", "keep_running"))
                .addOutput(valueInfo("again", BOOL.descriptor(SCALAR)))
                .addOutput(OnnxValueTypes.port("next_history", sequence));
        if (gradient == ConditionalGradient.UNUSED_MASK) {
            var wide = FLOAT.descriptor(Shape.of(4));
            var off = GraphProto.newBuilder().setName("off_target")
                    .addNode(node("Dropout", "drawn_wide", "wide", "", "enter").addAttribute(integer("seed", SEED)))
                    .addOutput(valueInfo("drawn_wide", wide));
            var skip = GraphProto.newBuilder().setName("skip_off_target")
                    .addNode(node("Identity", "plain_wide", "wide")).addOutput(valueInfo("plain_wide", wide));
            body.addNode(0, node("Concat", "wide", "x", "x", "x", "x").addAttribute(integer("axis", 0)))
                    .addNode(2, node("If", "unused", "draw_here").addAttribute(branch("then_branch", off)).addAttribute(branch("else_branch", skip)));
        }
        var graph = GraphProto.newBuilder().setName("gradient_conditional_sequence_loop")
                .addInput(valueInfo("x", vector))
                .addInput(valueInfo("steps", INT.descriptor(SCALAR)))
                .addInput(valueInfo("flags", BOOL.descriptor(Shape.of(2))))
                .addInput(valueInfo("point", vector))
                .addInput(valueInfo("point_steps", INT.descriptor(SCALAR)))
                .addInput(valueInfo("point_flags", BOOL.descriptor(Shape.of(2))))
                .addInitializer(tensor("enter", BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("one", FLOAT, SCALAR).addFloatData(1))
                .addInitializer(tensor("zero", FLOAT, SCALAR).addFloatData(0))
                .addNode(node("SequenceConstruct", "initial", "x"));
        if (nested) graph.addInput(valueInfo("gate", BOOL.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))));
        String steps = "steps";
        if (gradient == ConditionalGradient.TRIP_COUNT) {
            graph.addInitializer(tensor("one_step", INT, SCALAR).addInt64Data(1))
                    .addNode(node("Loop", "adjusted_steps", "one_step", "enter", "steps")
                            .addAttribute(branch("body", tripCountBody())));
            steps = "adjusted_steps";
        }
        if (gradient == ConditionalGradient.INDEPENDENT_LOOP)
            graph.addNode(node("Loop", "independent_samples", "steps", "enter", "initial").addAttribute(branch("body", body)));
        var observed = node("Loop", "samples", steps, "enter", "initial").addAttribute(branch("body", body));
        if (gradient == ConditionalGradient.REPLACEMENT || nested) observed.setName("selected_dropout");
        graph.addNode(observed)
                .addNode(node("ConcatFromSequence", "flat", "samples").addAttribute(integer("axis", 0)))
                .addNode(node("ReduceSum", "loss", "flat").addAttribute(integer("keepdims", 0)))
                .addOutput(valueInfo("loss", FLOAT.descriptor(SCALAR)));
        if (gradient == ConditionalGradient.INTERMEDIATE_CUT) {
            graph.addNode(node("Gradient", "d_flat", "flat").setDomain(TRAINING)
                            .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                    .setS(ByteString.copyFromUtf8("loss")))
                            .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                    .addStrings(ByteString.copyFromUtf8("flat"))))
                    .addOutput(valueInfo("d_flat", FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))));
        } else {
            graph.addNode(conditionalGradient("dx", "x", "steps", "flags", nested)).addOutput(valueInfo("dx", vector));
            if (gradient == ConditionalGradient.REPLACEMENT || nested)
                graph.addNode(conditionalGradient("point_dx", "point", "point_steps", "point_flags", nested))
                        .addOutput(valueInfo("point_dx", vector));
        }
        graph.addNode(node("Greater", "retained", "flat", "zero"))
                .addOutput(valueInfo("retained", BOOL.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))));
        if (gradient == ConditionalGradient.INDEPENDENT_LOOP)
            graph.addNode(node("SequenceLength", "independent_length", "independent_samples"))
                    .addOutput(valueInfo("independent_length", INT.descriptor(SCALAR)));
        return Files.write(directory.resolve("conditional-source.onnx"), ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
    }

    private static GraphProto.Builder tripCountBody() {
        var index = INT.descriptor(SCALAR);
        var bool = BOOL.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("draw_for_limit")
                .addInitializer(tensor("first_item", INT, SCALAR).addInt64Data(0))
                .addNode(node("Dropout", "drawn_for_limit", "x", "", "enter").addAttribute(integer("seed", SEED)))
                .addNode(node("SequenceConstruct", "members", "drawn_for_limit"))
                .addNode(node("SequenceAt", "member", "members", "first_item"))
                .addNode(node("Size", "width", "member"))
                .addNode(node("Add", "limit", "width", "one_step"))
                .addOutput(valueInfo("limit", index));
        var no = GraphProto.newBuilder().setName("keep_limit")
                .addNode(node("Identity", "unchanged_limit", "previous_limit")).addOutput(valueInfo("unchanged_limit", index));
        return GraphProto.newBuilder().setName("calculate_limit")
                .addInput(valueInfo("i", index)).addInput(valueInfo("active", bool)).addInput(valueInfo("previous_limit", index))
                .addNode(node("If", "new_limit", "active").addAttribute(branch("then_branch", yes)).addAttribute(branch("else_branch", no)))
                .addNode(node("Identity", "run_again", "active"))
                .addOutput(valueInfo("run_again", bool)).addOutput(valueInfo("new_limit", index));
    }

    private static AttributeProto.Builder branch(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(graph);
    }

    private static NodeProto.Builder conditionalGradient(String output, String point, String steps, String flags, boolean nested) {
        var fixed = AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                .addStrings(ByteString.copyFromUtf8("steps")).addStrings(ByteString.copyFromUtf8("flags"));
        var gradient = node("Gradient", output, point, steps, flags).setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                        .addStrings(ByteString.copyFromUtf8("x")));
        if (nested) {
            gradient.addInput("gate");
            fixed.addStrings(ByteString.copyFromUtf8("gate"));
        }
        return gradient.addAttribute(fixed);
    }

    private ModelArtifact loadNative(Path source) {
        var model = assertDoesNotThrow(() -> Onnx.read(source), "wire Gradient@1 import");
        var artifact = directory.resolve("gradient.synmodel");
        assertDoesNotThrow(() -> Artifacts.save(artifact, model), "native artifact save");
        return assertDoesNotThrow(() -> Artifacts.load(artifact), "native artifact reload");
    }

    private static void checkExecution(String stage, ModelArtifact model, String backend) {
        var context = stage + " " + backend + " CPU";
        assertEquals(List.of("x", "steps"), model.program().inputNames(), context);
        assertEquals(List.of("masks", "y", "dx"), model.program().outputNames(), context);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = assertDoesNotThrow(() -> Execution.on(runtime).load(model).compileInference(),
                     context + " compile")) {
            // One step, then two kept steps, then two mixed steps from the same advancing cursor.
            for (byte[] expectedMasks : new byte[][]{{1}, {1, 1}, {0, 1}}) {
                int steps = expectedMasks.length;
                var path = context + " steps=" + steps + " expected keeps=" + (expectedMasks[0] + steps - 1);
                var before = rng(session.snapshot(), path);
                var operands = List.of(HostValue.floats(SCALAR, POINT), HostValue.longs(SCALAR, steps));
                var values = assertDoesNotThrow(() -> session.run(operands), path + " execution");
                assertEquals(BOOL.descriptor(Shape.of(steps)), values.getFirst().descriptor(), path + " mask type");
                var masks = values.getFirst().toByteArray();
                assertArrayEquals(expectedMasks, masks, path + " executed masks");
                int kept = 0;
                for (byte mask : masks) if (mask != 0) kept++;
                assertEquals(FLOAT.descriptor(SCALAR), values.get(1).descriptor(), path + " forward type");
                assertEquals(FLOAT.descriptor(SCALAR), values.get(2).descriptor(), path + " gradient type");
                assertArrayEquals(new float[]{2 * POINT * kept}, values.get(1).toFloatArray(), 0, path + " forward");
                assertArrayEquals(new float[]{2 * kept}, values.get(2).toFloatArray(), 0, path + " gradient");
                assertArrayEquals(new long[]{before[0], before[1] + steps}, rng(session.snapshot(), path),
                        path + " RNG cursor must advance once per forward step, never for the gradient");
            }
        }
    }

    private static long[] rng(StateSnapshot snapshot, String context) {
        var entries = snapshot.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).toList();
        assertEquals(1, entries.size(), context + " private RNG state");
        var entry = entries.getFirst();
        assertEquals(INT.descriptor(Shape.of(2)), entry.descriptor(), context + " RNG cursor type");
        return snapshot.data(entry.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
    }

    private Path writeSource() throws IOException {
        var sequence = new ValueType.Sequence(new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var body = GraphProto.newBuilder().setName("sample_and_append")
                .addInput(valueInfo("iteration", INT.descriptor(SCALAR)))
                .addInput(valueInfo("active", BOOL.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("history", sequence))
                .addInitializer(tensor("ratio", FLOAT, SCALAR).addFloatData(0.5f))
                .addInitializer(tensor("training", BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Dropout", "sample", "x", "ratio", "training").addOutput("mask")
                        .addAttribute(integer("seed", SEED)))
                .addNode(node("SequenceInsert", "appended", "history", "sample"))
                .addNode(node("Identity", "again", "active"))
                .addOutput(valueInfo("again", BOOL.descriptor(SCALAR)))
                .addOutput(OnnxValueTypes.port("appended", sequence))
                .addOutput(valueInfo("mask", BOOL.descriptor(SCALAR)));
        var masks = valueInfo("masks", BOOL.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown())));
        var graph = GraphProto.newBuilder().setName("dropout_loop_gradient")
                .addInput(valueInfo("x", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("steps", INT.descriptor(SCALAR)))
                .addInitializer(tensor("enter", BOOL, SCALAR).addInt32Data(1))
                .addNode(node("SequenceEmpty", "empty").addAttribute(integer("dtype", FLOAT.number)))
                .addNode(node("Loop", "samples", "steps", "enter", "empty").addOutput("masks")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(node("ConcatFromSequence", "stack", "samples")
                        .addAttribute(integer("axis", 0)).addAttribute(integer("new_axis", 1)))
                .addNode(node("ReduceSum", "y", "stack").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x", "steps").setDomain(TRAINING)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("y")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("steps"))))
                .addOutput(masks).addOutput(valueInfo("y", FLOAT.descriptor(SCALAR)))
                .addOutput(valueInfo("dx", FLOAT.descriptor(SCALAR)));
        return Files.write(directory.resolve("source.onnx"), ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
    }
}
