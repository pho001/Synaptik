package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static io.github.pho001.synaptik.extensions.onnx.OnnxStructuredGradientTest.splitmix;
import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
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
        var source = writeConditionalSource();
        OnnxConformance.checkPortableRoundTrip(source, source);
        var model = loadNative(source);
        assertAll(() -> checkConditionalGradient(model, "xla"), () -> checkConditionalGradient(model, "iree"));

        var exported = directory.resolve("conditional-export.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(exported, model));
        assertTrue(refusal.getMessage().contains("Private RNG"), refusal::getMessage);
        System.out.println("G1 standard export refused: " + refusal.getMessage());
    }

    private static void checkConditionalGradient(ModelArtifact model, String backend) {
        var vector = Shape.of(1);
        var maskType = BOOL.descriptor(Shape.of(2));
        var forward = HostValue.copyOf(maskType, new byte[]{1, 0});
        var replacement = HostValue.copyOf(maskType, new byte[]{0, 1});
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            // Advance through both kept and dropped draws. The zero-trip replacement still sees the initial member.
            for (long steps : new long[]{2, 0, 2, 2}) {
                var before = rng(session.snapshot(), backend);
                float drop = splitmix(SEED, before[1]) < 0 ? 2 : 0;
                var results = session.run(List.of(HostValue.floats(vector, 3), HostValue.longs(SCALAR, 2), forward,
                        HostValue.floats(vector, 7), HostValue.longs(SCALAR, steps), replacement));
                assertEquals(FLOAT.descriptor(SCALAR), results.get(0).descriptor(), backend);
                assertArrayEquals(new float[]{3 * (3 + drop)}, results.get(0).toFloatArray(), 0, backend + " loss");
                assertEquals(FLOAT.descriptor(vector), results.get(1).descriptor(), backend);
                assertArrayEquals(new float[]{3 + drop}, results.get(1).toFloatArray(), 0, backend + " forward gradient");
                assertEquals(FLOAT.descriptor(vector), results.get(2).descriptor(), backend);
                assertArrayEquals(new float[]{steps == 0 ? 1 : 2 + 2 * drop}, results.get(2).toFloatArray(), 0,
                        backend + " replacement gradient");
                assertArrayEquals(new long[]{before[0], before[1] + 1}, rng(session.snapshot(), backend), backend);
            }
        }
    }

    private Path writeConditionalSource() throws IOException {
        var vector = FLOAT.descriptor(Shape.of(1));
        var sequence = new ValueType.Sequence(new ValueType.Tensor(vector));
        var yes = GraphProto.newBuilder().setName("draw")
                .addNode(node("Dropout", "drawn", "x", "", "enter").addAttribute(integer("seed", SEED)))
                .addOutput(valueInfo("drawn", vector));
        var no = GraphProto.newBuilder().setName("skip")
                .addNode(node("Identity", "plain", "x")).addOutput(valueInfo("plain", vector));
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
        var graph = GraphProto.newBuilder().setName("gradient_conditional_sequence_loop")
                .addInput(valueInfo("x", vector))
                .addInput(valueInfo("steps", INT.descriptor(SCALAR)))
                .addInput(valueInfo("flags", BOOL.descriptor(Shape.of(2))))
                .addInput(valueInfo("point", vector))
                .addInput(valueInfo("point_steps", INT.descriptor(SCALAR)))
                .addInput(valueInfo("point_flags", BOOL.descriptor(Shape.of(2))))
                .addInitializer(tensor("enter", BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("one", FLOAT, SCALAR).addFloatData(1))
                .addNode(node("SequenceConstruct", "initial", "x"))
                .addNode(node("Loop", "samples", "steps", "enter", "initial").addAttribute(branch("body", body)))
                .addNode(node("ConcatFromSequence", "flat", "samples").addAttribute(integer("axis", 0)))
                .addNode(node("ReduceSum", "loss", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(conditionalGradient("dx", "x", "steps", "flags"))
                .addNode(conditionalGradient("point_dx", "point", "point_steps", "point_flags"))
                .addOutput(valueInfo("loss", FLOAT.descriptor(SCALAR)))
                .addOutput(valueInfo("dx", vector)).addOutput(valueInfo("point_dx", vector));
        return Files.write(directory.resolve("conditional-source.onnx"), ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
    }

    private static AttributeProto.Builder branch(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(graph);
    }

    private static NodeProto.Builder conditionalGradient(String output, String point, String steps, String flags) {
        return node("Gradient", output, point, steps, flags).setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                        .addStrings(ByteString.copyFromUtf8("x")))
                .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                        .addStrings(ByteString.copyFromUtf8("steps")).addStrings(ByteString.copyFromUtf8("flags")));
    }

    private ModelArtifact loadNative(Path source) {
        var model = assertDoesNotThrow(() -> Onnx.read(source), "wire Gradient@1 import");
        var artifact = directory.resolve("gradient.synmodel");
        assertDoesNotThrow(() -> Artifacts.save(artifact, model), "native artifact save");
        return assertDoesNotThrow(() -> Artifacts.loadCurrent(artifact), "native artifact reload");
    }

    private static void checkExecution(String stage, ModelArtifact model, String backend) {
        var context = stage + " " + backend + " CPU";
        assertEquals(List.of("x", "steps"), model.program().inputNames(), context);
        assertEquals(List.of("masks", "y", "dx"), model.program().outputNames(), context);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = assertDoesNotThrow(() -> Execution.on(runtime).load(model).polymorphic().compileInference(),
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
