package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class OnnxDropoutTest {
    private static final long SEED = 0x5eed_1234_8765L;
    private static final int SIZE = 1024;
    private static final Shape VECTOR = Shape.of(SIZE);
    private static final TensorDescriptor MASK = new TensorDescriptor(DataType.BOOL, VECTOR);
    private static final TensorDescriptor RNG = new TensorDescriptor(DataType.INT64, Shape.of(2));
    private static final List<String> PROVIDERS = List.of("xla", "iree");
    @TempDir Path directory;

    @Test void seededDropoutAdvancesCommitsAndReplaysOnlySuccessfulActiveCalls() throws Exception {
        var graph = GraphProto.newBuilder().setName("seeded_dropout")
                .addInput(port("data", OnnxTensor.FLOAT32, SIZE)).addInput(port("ratio", OnnxTensor.FLOAT64))
                .addInput(port("training", OnnxTensor.BOOL))
                .addNode(seededDropout(List.of("data", "ratio", "training"), "y", "keep"))
                .addOutput(port("y", OnnxTensor.FLOAT32, SIZE)).addOutput(port("keep", OnnxTensor.BOOL, SIZE));
        var file = directory.resolve("initial.synmodel");
        Artifacts.save(file, importGraph(18, graph));
        var model = Artifacts.load(file);
        assertEquals(List.of("data", "ratio", "training"), model.program().inputNames());
        assertEquals(List.of("y", "keep"), model.program().outputNames());
        var exportedFile = directory.resolve("roundtrip.onnx");
        Onnx.write(exportedFile, model);
        var exported = readGraph(exportedFile);
        assertEquals(model.program().inputNames(), exported.getInputList().stream().map(ValueInfoProto::getName).toList());
        assertEquals(model.program().outputNames(), exported.getOutputList().stream().map(ValueInfoProto::getName).toList());
        assertEquals(0, exported.getInitializerCount(), "private RNG state must not become an ONNX initializer");
        assertTrue(exported.getNodeList().stream().allMatch(n -> List.of("Identity", "Dropout").contains(n.getOpType())));
        var dropout = node(exported, "Dropout");
        assertEquals(List.of("data", "ratio", "training"), dropout.getInputList());
        assertSeed(dropout);
        var reimported = Onnx.read(exportedFile);
        var data = data();
        var active = inputs(data, 0.25, true);
        var checkpoint = directory.resolve("checkpoint.synmodel");
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                List<HostValue> first, second;
                long[] afterFirst;
                try (var session = execution.load(model).compileInference()) {
                    var initial = session.snapshot();
                    first = session.run(active);
                    assertEquals(MASK, first.get(1).descriptor(), provider);
                    OnnxConformance.compareTrainingDropout(data, 0.25f, first);
                    var snapshot = session.snapshot();
                    afterFirst = rng(snapshot);
                    assertAdvance(rng(initial), afterFirst, SIZE, provider);

                    for (var inactive : List.of(inputs(data, 0.25, false), inputs(data, Double.NaN, false),
                            inputs(data, 0, true), inputs(data, -0.0, true))) {
                        assertIdentity(data, session.run(inactive), provider);
                        assertArrayEquals(afterFirst, rng(session.snapshot()), provider);
                    }
                    for (double invalid : new double[]{-0.125, 1, Double.NaN, Double.POSITIVE_INFINITY}) {
                        assertThrows(IllegalArgumentException.class, () -> session.run(inputs(data, invalid, true)), provider);
                        assertArrayEquals(afterFirst, rng(session.snapshot()), provider);
                    }

                    session.save(checkpoint);
                    second = session.run(active);
                    OnnxConformance.compareTrainingDropout(data, 0.25f, second);
                    assertFalse(Arrays.equals(first.get(1).toByteArray(), second.get(1).toByteArray()), provider);
                    assertAdvance(afterFirst, rng(session.snapshot()), SIZE, provider);
                    session.restore(snapshot);
                    assertValues(second, session.run(active), provider);
                    session.restore(initial);
                    assertValues(first, session.run(active), provider);
                }
                try (var resumed = execution.load(Artifacts.load(checkpoint)).compileInference()) {
                    assertArrayEquals(afterFirst, rng(resumed.snapshot()), provider);
                    assertValues(second, resumed.run(active), provider);
                }
                for (var startingModel : List.of(model, reimported)) {
                    try (var fresh = execution.load(startingModel).compileInference()) {
                        assertValues(first, fresh.run(active), provider);
                        assertValues(second, fresh.run(active), provider);
                    }
                }
            }
        }
    }

    @Test void gradientAndJacobianReuseTheForwardMaskWithoutAdvancingRng() throws Exception {
        int lanes = 8;
        String training = "ai.onnx.preview.training";
        var graph = GraphProto.newBuilder().setName("dropout_adjoint")
                .addInput(port("x", OnnxTensor.FLOAT32, lanes)).addInput(port("ratio", OnnxTensor.FLOAT64))
                .addInput(port("training", OnnxTensor.BOOL))
                .addNode(seededDropout(List.of("x", "ratio", "training"), "y", "keep"))
                .addNode(NodeProto.newBuilder().setOpType("ReduceSum").addInput("y").addOutput("loss")
                        .addAttribute(OnnxExport.integer("keepdims", 0)))
                .addOutput(port("keep", OnnxTensor.BOOL, lanes))
                .addOutput(port("dx", OnnxTensor.FLOAT32, lanes))
                .addOutput(port("jac", OnnxTensor.FLOAT32, lanes, lanes));
        for (var target : List.of("loss", "y")) {
            graph.addNode(NodeProto.newBuilder().setDomain(training).setOpType("Gradient")
                    .addAllInput(List.of("x", "ratio", "training")).addOutput(target.equals("loss") ? "dx" : "jac")
                    .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                            .setS(ByteString.copyFromUtf8(target)))
                    .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                            .addStrings(ByteString.copyFromUtf8("x")))
                    .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeProto.AttributeType.STRINGS)
                            .addStrings(ByteString.copyFromUtf8("ratio")).addStrings(ByteString.copyFromUtf8("training"))));
        }
        var source = directory.resolve("gradient.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var artifact = directory.resolve("gradient.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var nativeModel = Artifacts.load(artifact);
        var exported = directory.resolve("gradient_export.onnx");
        Onnx.write(exported, nativeModel);
        assertEquals(1, readGraph(exported).getNodeList().stream().filter(n -> n.getOpType().equals("Dropout")).count());
        var imported = Onnx.read(exported);
        var x = HostValue.floats(Shape.of(lanes), 1, 2, 3, 4, 5, 6, 7, 8);
        for (var provider : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(nativeModel, imported)) {
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    for (boolean active : List.of(true, false)) {
                        var before = rng(session.snapshot());
                        var values = session.run(inputs(x, active ? 0.5 : Double.NaN, active));
                        var mask = values.getFirst().toByteArray();
                        var dx = new float[lanes];
                        var jacobian = new float[lanes * lanes];
                        for (int i = 0; i < lanes; i++)
                            jacobian[i * lanes + i] = dx[i] = active ? 2 * mask[i] : 1;
                        assertArrayEquals(dx, values.get(1).toFloatArray(), 0, provider);
                        assertArrayEquals(jacobian, values.get(2).toFloatArray(), 0, provider);
                        assertAdvance(before, rng(session.snapshot()), active ? lanes : 0, provider);
                    }
                }
            }
        }
    }

    @Test void rankedReplacementPointReplaysFromTheOriginalCounterWithoutCommittingAnotherDraw() throws Exception {
        int lanes = 8;
        String training = "ai.onnx.preview.training";
        var graph = GraphProto.newBuilder().setName("dropout_replay")
                .addInput(port("x", OnnxTensor.FLOAT32, lanes)).addInput(port("replacement", OnnxTensor.FLOAT32, lanes))
                .addInput(port("mode", OnnxTensor.BOOL))
                .addInput(port("replacement_mode", OnnxTensor.BOOL))
                .addNode(seededDropout(List.of("x", "", "mode"), "y", "keep"))
                .addNode(NodeProto.newBuilder().setOpType("Mul").addAllInput(List.of("y", "y")).addOutput("squared"))
                .addNode(NodeProto.newBuilder().setOpType("ReduceSum").addInput("squared").addOutput("loss")
                        .addAttribute(OnnxExport.integer("keepdims", 0)))
                .addNode(NodeProto.newBuilder().setDomain(training).setOpType("Gradient")
                        .addAllInput(List.of("replacement", "replacement_mode")).addOutput("dx")
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("mode"))))
                .addOutput(port("keep", OnnxTensor.BOOL, lanes)).addOutput(port("dx", OnnxTensor.FLOAT32, lanes));
        var source = directory.resolve("replay.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var file = directory.resolve("replay.synmodel");
        Artifacts.save(file, Onnx.read(source));
        var artifact = Artifacts.load(file);
        var excluded = directory.resolve("nonportable.onnx");
        assertThrows(java.io.IOException.class, () -> Onnx.write(excluded, artifact));
        assertFalse(Files.exists(excluded));
        var x = HostValue.floats(Shape.of(lanes), 1, 2, 3, 4, 5, 6, 7, 8);
        float[] alternate = {-3, 2, 1, -4, -5, 2, 8, -9};
        var replacement = HostValue.floats(Shape.of(lanes), alternate);
        for (var provider : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                                           var session = Execution.on(runtime).load(artifact).compileInference()) {
            for (boolean replacementTraining : List.of(true, false)) {
                var before = rng(session.snapshot());
                var values = session.run(List.of(x, replacement, mode(true), mode(replacementTraining)));
                var mask = values.getFirst().toByteArray();
                var expected = new float[lanes];
                for (int i = 0; i < lanes; i++) expected[i] = (replacementTraining ? 8 * mask[i] : 2) * alternate[i];
                assertArrayEquals(expected, values.getLast().toFloatArray(), 0, provider);
                assertAdvance(before, rng(session.snapshot()), lanes, provider);
            }
        }
    }

    @Test void runtimeRankReplacementUsesTheChosenPrimalAndDoesNotPublishItsRng() throws Exception {
        int lanes = 8;
        String training = "ai.onnx.preview.training";
        var matrixDescriptor = OnnxTensor.FLOAT32.descriptor(Shape.of(2, 4));
        var yes = GraphProto.newBuilder().setName("matrix")
                .addInitializer(TensorProto.newBuilder().setName("dims").setDataType(OnnxTensor.INT64.number)
                        .addDims(2).addInt64Data(2).addInt64Data(4))
                .addInitializer(TensorProto.newBuilder().setName("gain").setDataType(OnnxTensor.FLOAT32.number)
                        .addFloatData(3))
                .addNode(OnnxQuantizedTest.node("Reshape", "shaped", "x", "dims"))
                .addNode(OnnxQuantizedTest.node("Mul", "matrix", "shaped", "gain"))
                .addOutput(OnnxExport.valueInfo("matrix", matrixDescriptor));
        var no = GraphProto.newBuilder().setName("vector")
                .addNode(OnnxQuantizedTest.node("Identity", "vector", "x"))
                .addOutput(port("vector", OnnxTensor.FLOAT32, lanes));
        var choose = OnnxQuantizedTest.node("If", "chosen", "choose")
                .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeProto.AttributeType.GRAPH).setG(yes))
                .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeProto.AttributeType.GRAPH).setG(no));
        var graph = GraphProto.newBuilder().setName("runtime_dropout_replay")
                .addInput(port("x", OnnxTensor.FLOAT32, lanes)).addInput(port("replacement", OnnxTensor.FLOAT32, lanes))
                .addInput(port("choose", OnnxTensor.BOOL)).addInput(port("alternate", OnnxTensor.BOOL))
                .addInput(port("mode", OnnxTensor.BOOL)).addNode(choose)
                .addNode(seededDropout(List.of("chosen", "", "mode"), "y", "mask"))
                .addOutput(OnnxExport.valueInfo("mask", OnnxTensor.BOOL.descriptor(Shape.unranked())));
        for (var name : List.of("first", "second")) {
            graph.addNode(NodeProto.newBuilder().setDomain(training).setOpType("Gradient")
                    .addAllInput(List.of("replacement", "alternate", "mode")).addOutput(name)
                    .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                            .setS(ByteString.copyFromUtf8("y")))
                    .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                            .addStrings(ByteString.copyFromUtf8("x")))
                    .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeProto.AttributeType.STRINGS)
                            .addStrings(ByteString.copyFromUtf8("choose")).addStrings(ByteString.copyFromUtf8("mode"))));
            graph.addOutput(OnnxExport.valueInfo(name, OnnxTensor.FLOAT32.descriptor(Shape.unranked())));
        }
        var source = directory.resolve("runtime-dropout-replay.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var file = directory.resolve("runtime-dropout-replay.synmodel");
        Artifacts.save(file, Onnx.read(source));
        var saved = Artifacts.load(file);
        var x = HostValue.floats(Shape.of(lanes), 1, 2, 3, 4, 5, 6, 7, 8);
        var replacement = HostValue.floats(Shape.of(lanes), -8, 7, 6, 5, 4, 3, 2, -1);
        for (var backend : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                                            var session = Execution.on(runtime).load(saved).compileInference()) {
            for (boolean matrix : new boolean[]{true, false}) {
                var before = rng(session.snapshot());
                var actual = session.run(List.of(x, replacement, mode(!matrix), mode(matrix), mode(true)));
                assertEquals(matrix ? Shape.of(2, 4, lanes) : Shape.of(lanes, lanes), actual.get(1).descriptor().shape());
                byte[] mask = actual.getFirst().toByteArray();
                var expected = new float[lanes * lanes];
                for (int i = 0; i < lanes; i++) expected[i * (lanes + 1)] = mask[i] * (matrix ? 6 : 2);
                assertArrayEquals(expected, actual.get(1).toFloatArray(), 0, backend);
                assertArrayEquals(actual.get(1).toByteArray(), actual.getLast().toByteArray(), backend);
                assertAdvance(before, rng(session.snapshot()), lanes, backend);
            }
        }
    }

    @Test void bfloat16RatioRequiresOpset22AndKeepsItsTrainingSemanticsAfterExport() throws Exception {
        var graph = GraphProto.newBuilder().setName("bfloat16_ratio")
                .addInput(port("x", OnnxTensor.FLOAT32, SIZE)).addInput(port("ratio", OnnxTensor.BFLOAT16))
                .addInput(port("training", OnnxTensor.BOOL))
                .addOutput(port("y", OnnxTensor.FLOAT32, SIZE)).addOutput(port("keep", OnnxTensor.BOOL, SIZE))
                .addNode(seededDropout(List.of("x", "ratio", "training"), "y", "keep"));
        var failure = assertThrows(IOException.class, () -> importGraph(21, graph));
        assertTrue(failure.getMessage().contains("BFLOAT16 ratio requires opset 22"), failure::getMessage);
        var model = importGraph(22, graph);
        var file = directory.resolve("bfloat16.onnx");
        Onnx.write(file, model);
        var reimported = Onnx.read(file);
        var bytes = ByteBuffer.allocate(Short.BYTES).order(ByteOrder.nativeOrder())
                .putShort(BFloat16Bits.fromFloat(.25f)).array();
        var ratio = HostValue.copyOf(new TensorDescriptor(DataType.BFLOAT16, Shape.scalar()), bytes);
        var x = data();
        var arguments = List.of(x, ratio, mode(true));
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var source = Execution.on(runtime).load(model).compileInference();
                 var decoded = Execution.on(runtime).load(reimported).compileInference()) {
                var expected = source.run(arguments);
                OnnxConformance.compareTrainingDropout(x, .25f, expected);
                assertValues(expected, decoded.run(arguments), provider);
            }
        }
    }

    @Test void omittedRatioDefaultsToHalfAndMaskCanBeOmitted() throws Exception {
        var graph = GraphProto.newBuilder().setName("dropout_y_only")
                .addInput(port("x", OnnxTensor.FLOAT64, SIZE)).addInput(port("mode", OnnxTensor.BOOL))
                .addNode(NodeProto.newBuilder().setOpType("Dropout").addAllInput(List.of("x", "", "mode"))
                        .addAllOutput(List.of("y", "")))
                .addOutput(port("y", OnnxTensor.FLOAT64, SIZE));
        var model = importGraph(18, graph);
        var lanes = new double[SIZE];
        for (int i = 0; i < SIZE; i++) lanes[i] = i % 2 == 0 ? i + 1 : -i - 1;
        var data = HostValue.doubles(VECTOR, lanes);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var before = rng(session.snapshot());
                assertValues(List.of(data), session.run(List.of(data, mode(false))), provider);
                assertArrayEquals(before, rng(session.snapshot()), provider);
                var actual = session.run(List.of(data, mode(true)));
                assertEquals(1, actual.size(), provider);
                assertEquals(data.descriptor(), actual.getFirst().descriptor(), provider);
                int dropped = 0;
                var y = actual.getFirst().toDoubleArray();
                for (int i = 0; i < SIZE; i++) {
                    if (y[i] == 0) dropped++;
                    else assertEquals(2 * lanes[i], y[i], 0, provider);
                }
                assertTrue(Math.abs(dropped - SIZE / 2.0) <= 3 * Math.sqrt(SIZE), provider + ": " + dropped);
                assertAdvance(before, rng(session.snapshot()), SIZE, provider);
            }
        }
    }

    @Test void replacementKeepsUpstreamAnnotationsAndSeparatesDuplicateDisplayNamesFromStreams() throws Exception {
        var original = importGraph(18, GraphProto.newBuilder().setName("labels")
                .addInput(port("x", OnnxTensor.FLOAT32, SIZE))
                .addNode(OnnxQuantizedTest.node("Relu", "r", "x").setName("relu").setDocString("retain me"))
                .addNode(seededDropout(List.of("r"), "a").setName("/module/Dropout"))
                .addNode(seededDropout(List.of("a"), "b").setName("gate"))
                .addNode(seededDropout(List.of("b"), "c").setName("gate"))
                .addOutput(port("c", OnnxTensor.FLOAT32, SIZE)));
        var revision = ModelRevision.open(original);
        for (var layer : revision.definition().children()) {
            if (!layer.layer().kind().equals("Dropout")) continue;
            var id = layer.useId().orElseThrow();
            assertTrue(revision.canReplaceWithTrainingDropout(id));
            revision = revision.withTrainingDropout(id, .25, SEED);
        }
        var path = directory.resolve("labels.synmodel");
        Artifacts.save(path, revision.build(true).artifact());
        var saved = Artifacts.load(path);
        assertEquals(3, saved.state().schema().entries().size());
        var layers = ModelRevision.open(saved).definition().children();
        assertEquals(List.of("relu", "/module/Dropout", "gate", "gate"),
                layers.stream().limit(4).map(use -> use.layer().name()).toList());
        assertEquals(3, layers.stream().flatMap(use -> use.stateUses().stream()).map(ModelStructure.StateUse::slot).distinct().count());
        var annotations = saved.program().annotations().orElseThrow().nodes();
        assertEquals(1, annotations.size());
        assertEquals("relu", annotations.get(0).name());
        assertEquals("retain me", annotations.get(0).document());
    }

    @Test void rootSeedOverridesTheNewStreamSeedOnlyWhenConfigured() throws Exception {
        var original = importGraph(18, GraphProto.newBuilder().setName("seed")
                .addInput(port("x", OnnxTensor.FLOAT32, SIZE))
                .addNode(seededDropout(List.of("x"), "y").setName("gate"))
                .addOutput(port("y", OnnxTensor.FLOAT32, SIZE)));
        var revision = ModelRevision.open(original);
        var id = revision.definition().children().getFirst().useId().orElseThrow();
        var configured = revision.withInitializationSettings(new InitializationSettings(java.util.OptionalLong.of(42),
                Optional.empty(), Optional.empty()));
        for (var draft : List.of(revision, configured)) {
            var a = draft.withTrainingDropout(id, .25, 100).build(true).artifact();
            var b = draft.withTrainingDropout(id, .25, 101).build(true).artifact();
            assertEquals(draft == configured, Arrays.equals(rng(a.state()), rng(b.state())));
        }
    }

    @Test void cannotReplaceDropoutWithALiveModeOrAPublishedMask() throws Exception {
        for (boolean controlled : List.of(false, true)) {
            var graph = GraphProto.newBuilder().setName("controlled")
                    .addInput(port("x", OnnxTensor.FLOAT32, SIZE)).addOutput(port("y", OnnxTensor.FLOAT32, SIZE));
            if (controlled) graph.addInput(port("mode", OnnxTensor.BOOL))
                    .addNode(seededDropout(List.of("x", "", "mode"), "y"));
            else graph.addNode(seededDropout(List.of("x"), "y", "mask")).addOutput(port("mask", OnnxTensor.BOOL, SIZE));
            var artifact = importGraph(18, graph);
            var revision = ModelRevision.open(artifact);
            var id = java.util.UUID.randomUUID();
            assertTrue(revision.authoredSource().isEmpty());
            assertFalse(revision.canReplaceWithTrainingDropout(id));
            assertThrows(IllegalArgumentException.class, () -> revision.withTrainingDropout(id, .5, SEED));
            assertEquals(artifact.program().inference(), revision.build(true).artifact().program().inference());
        }
    }

    @Test void onlyTheSecondConcatenatedDropoutDrawsAMask() throws Exception {
        var original = importGraph(18, GraphProto.newBuilder().setName("branches")
                .addInput(port("x", OnnxTensor.FLOAT32, SIZE))
                .addNode(seededDropout(List.of("x"), "a").setName("plain"))
                .addNode(seededDropout(List.of("x"), "b").setName("gate"))
                .addNode(NodeProto.newBuilder().setOpType("Concat").addAllInput(List.of("a", "b"))
                        .addAttribute(OnnxExport.integer("axis", 0)).addOutput("y"))
                .addOutput(port("y", OnnxTensor.FLOAT32, 2 * SIZE)));
        var initial = ModelRevision.open(original);
        var gate = initial.definition().children().get(1).useId().orElseThrow();
        var path = directory.resolve("branches.synmodel");
        Artifacts.save(path, initial.withTrainingDropout(gate, .5, SEED).build(true).artifact());
        var saved = Artifacts.load(path);
        var model = ModelRevision.open(saved).build(true).model().orElseThrow();
        var data = data();
        var reference = Model.builder().inputExact(data.descriptor()).seed(SEED).named("gate").dropout(.5).build();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var joined = Execution.on(runtime).load(trainingForward(model, saved.state())).compileInference();
             var expected = Execution.on(runtime).load(trainingForward(reference, reference.initialState())).compileInference()) {
            var out = joined.run(List.of(data)).getFirst().toFloatArray();
            var masked = expected.run(List.of(data)).getFirst().toFloatArray();
            assertFalse(Arrays.equals(masked, data.toFloatArray()));
            assertArrayEquals(data.toFloatArray(), Arrays.copyOfRange(out, 0, SIZE));
            assertArrayEquals(masked, Arrays.copyOfRange(out, SIZE, 2 * SIZE));
            assertArrayEquals(rng(expected.snapshot()), rng(joined.snapshot()));
        }
    }

    @Test void explicitlyReplacesOnlyTheInactiveBranchAndResumesItsStream() throws Exception {
        var original = importGraph(18, GraphProto.newBuilder().setName("inactive")
                .addInput(port("x", OnnxTensor.FLOAT32, SIZE))
                .addNode(seededDropout(List.of("x"), "y").setName("gate"))
                .addOutput(port("y", OnnxTensor.FLOAT32, SIZE)));
        var revision = ModelRevision.open(original);
        var source = revision.authoredSource().orElseThrow();
        var gate = source.structure().children().getFirst().useId().orElseThrow();
        var data = data();
        var inlet = new ModelStructure.Anchor(List.of(), source.graph().inputs().getFirst());
        var plain = Model.builder().inputExact(data.descriptor()).identity().build();
        var fork = revision.withBlock("plain", plain, List.of(inlet));
        var sibling = fork.definition().children().get(1);
        var both = fork.withOutput("side", sibling.anchor().orElseThrow());
        assertTrue(both.canReplaceWithTrainingDropout(gate));
        assertFalse(both.canReplaceWithTrainingDropout(sibling.useId().orElseThrow()));
        assertThrows(IllegalArgumentException.class, () -> both.withTrainingDropout(gate, 1, SEED));
        assertTrue(both.authoredSource().orElseThrow().modeInputIndex().isEmpty());
        var changed = both.withTrainingDropout(gate, .5, SEED).build(true).artifact();
        var path = directory.resolve("training.synmodel");
        Artifacts.save(path, changed);
        var saved = Artifacts.load(path);
        var reopened = ModelRevision.open(saved);
        var newId = reopened.definition().children().getFirst().useId().orElseThrow();
        assertNotEquals(gate, newId);
        assertEquals(sibling.useId(), reopened.definition().children().get(1).useId());
        assertTrue(reopened.canChangeDropoutProbability(newId));
        assertFalse(reopened.canReplaceWithTrainingDropout(newId));
        var reference = Model.builder().inputExact(data.descriptor()).seed(SEED).named("gate").dropout(.5).build();
        var model = reopened.build(true).model().orElseThrow();
        var detached = ModelRevision.open(trainingForward(reference, saved.state()));
        assertFalse(detached.canReplaceWithTrainingDropout(gate));
        assertThrows(IllegalArgumentException.class, () -> detached.withTrainingDropout(gate, .5, SEED));
        assertArrayEquals(rng(reference.initialState()), rng(saved.state()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var inference = Execution.on(runtime).load(saved).compileInference();
             var training = Execution.on(runtime).load(trainingForward(model, saved.state())).compileInference();
             var expected = Execution.on(runtime).load(trainingForward(reference, reference.initialState())).compileInference()) {
            assertValues(List.of(data, data), inference.run(List.of(data)), "inference");
            assertArrayEquals(rng(saved.state()), rng(inference.snapshot()));
            for (int step = 0; step < 2; step++) {
                var drawn = expected.run(List.of(data)).getFirst();
                assertFalse(Arrays.equals(data.toByteArray(), drawn.toByteArray()));
                assertValues(List.of(drawn, data), training.run(List.of(data)), "step " + step);
                assertArrayEquals(rng(expected.snapshot()), rng(training.snapshot()));
            }
            Artifacts.save(path, new ModelArtifact(saved.program(), training.snapshot()));
            var edited = ModelRevision.open(Artifacts.load(path)).withDropoutProbability(newId, .25).build(true);
            assertArrayEquals(rng(training.snapshot()), rng(edited.artifact().state()));
        }
    }

    private static ModelArtifact trainingForward(Model model, StateSnapshot snapshot) {
        var x = Tensor.input(data().descriptor());
        var rng = Tensor.input(RNG);
        var slots = Map.of("gate/rng", rng);
        var result = model.forward(List.of(x), slots, ForwardMode.TRAINING);
        var request = CaptureRequest.forward(result.outputs()).withInputs(List.of(x, rng));
        var graph = StateCapture.capture(request, model.schema(), slots, result.updates());
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), snapshot);
    }

    @Test void fixedControlsDistinguishInactiveDropoutFromAnActiveProgram() throws Exception {
        for (boolean active : List.of(false, true)) {
            for (float ratio : List.of(0f, .25f)) {
                var graph = GraphProto.newBuilder().setName("fixed")
                        .addInput(port("x", OnnxTensor.FLOAT32, SIZE))
                        .addInitializer(OnnxQuantizedTest.ints("mode", OnnxTensor.BOOL, Shape.scalar(), active ? 1 : 0))
                        .addInitializer(OnnxQuantizedTest.tensor("p", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(ratio))
                        .addNode(seededDropout(List.of("x", "p", "mode"), "y"))
                        .addOutput(port("y", OnnxTensor.FLOAT32, SIZE));
                var original = importGraph(18, graph);
                var path = directory.resolve("fixed.synmodel");
                Artifacts.save(path, original);
                var saved = Artifacts.load(path);
                boolean draws = active && ratio != 0;
                assertEquals(draws, saved.state().schema().entries().stream().anyMatch(e -> e.role() == StateRole.RNG));
                if (!draws) {
                    var use = saved.program().source().orElseThrow().structure().children().getFirst();
                    assertEquals("Dropout", use.layer().kind());
                    assertEquals((double) ratio, Double.parseDouble(use.attributes().get("probability")));
                } else assertTrue(saved.program().source().isEmpty());
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                     var first = Execution.on(runtime).load(original).compileInference();
                     var next = Execution.on(runtime).load(saved).compileInference()) {
                    for (int step = 0; step < 2; step++) {
                        var expected = first.run(List.of(data()));
                        var actual = next.run(List.of(data()));
                        assertValues(expected, actual, "step " + step);
                        if (draws) {
                            assertArrayEquals(rng(first.snapshot()), rng(next.snapshot()));
                            assertAdvance(rng(original.state()), rng(next.snapshot()), SIZE * (step + 1), "step " + step);
                        } else assertArrayEquals(data().toByteArray(), actual.getFirst().toByteArray());
                    }
                }
            }
        }
    }

    @Test void omittedModeIsInferenceAndHistoricalMaskUsesDataDtype() throws Exception {
        var modern = importGraph(18, GraphProto.newBuilder().setName("omitted_mode")
                .addInput(port("x", OnnxTensor.FLOAT32, SIZE)).addInput(port("r", OnnxTensor.FLOAT16))
                .addNode(seededDropout(List.of("x", "r"), "y", "mask"))
                .addOutput(port("y", OnnxTensor.FLOAT32, SIZE)).addOutput(port("mask", OnnxTensor.BOOL, SIZE)));
        var legacy = importGraph(7, GraphProto.newBuilder().setName("legacy_mask")
                .addInput(port("x", OnnxTensor.FLOAT64, 3))
                .addNode(NodeProto.newBuilder().setOpType("Dropout").addInput("x").addAllOutput(List.of("y", "mask")))
                .addOutput(port("y", OnnxTensor.FLOAT64, 3)).addOutput(port("mask", OnnxTensor.FLOAT64, 3)));
        for (var model : List.of(modern, legacy))
            assertTrue(model.state().schema().entries().stream().noneMatch(entry -> entry.role() == StateRole.RNG));
        var data = data();
        var legacyData = HostValue.doubles(Shape.of(3), -3, 0, 5);
        var half = HostValue.copyOf(new TensorDescriptor(DataType.FLOAT16, Shape.scalar()),
                ByteBuffer.allocate(2).order(ByteOrder.nativeOrder()).putShort(Float.floatToFloat16(0.75f)).array());
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                try (var session = execution.load(modern).compileInference()) {
                    assertIdentity(data, session.run(List.of(data, half)), provider);
                }
                try (var session = execution.load(legacy).compileInference()) {
                    assertValues(List.of(legacyData, HostValue.doubles(Shape.of(3), 1, 1, 1)),
                            session.run(List.of(legacyData)), provider);
                }
            }
        }
    }

    @Test void ifConsumesFromOneStreamOnlyInTheTakenBranch() throws Exception {
        var train = GraphProto.newBuilder().setName("train_branch")
                .addInitializer(TensorProto.newBuilder().setName("training").setDataType(OnnxTensor.BOOL.number).addInt32Data(1))
                .addNode(seededDropout(List.of("x", "", "training"), "train_y"))
                .addNode(seededDropout(List.of("x", "", "training"), "train_z"))
                .addOutput(port("train_y", OnnxTensor.FLOAT32, SIZE)).addOutput(port("train_z", OnnxTensor.FLOAT32, SIZE));
        var bypass = GraphProto.newBuilder().setName("bypass_branch")
                .addNode(NodeProto.newBuilder().setOpType("Identity").addInput("x").addOutput("bypass_y"))
                .addNode(NodeProto.newBuilder().setOpType("Identity").addInput("x").addOutput("bypass_z"))
                .addOutput(port("bypass_y", OnnxTensor.FLOAT32, SIZE)).addOutput(port("bypass_z", OnnxTensor.FLOAT32, SIZE));
        var model = importGraph(18, GraphProto.newBuilder().setName("conditional_dropout")
                .addInput(port("condition", OnnxTensor.BOOL)).addInput(port("x", OnnxTensor.FLOAT32, SIZE))
                .addNode(NodeProto.newBuilder().setOpType("If").addInput("condition").addAllOutput(List.of("y", "z"))
                        .addAttribute(branch("then_branch", train)).addAttribute(branch("else_branch", bypass)))
                .addOutput(port("y", OnnxTensor.FLOAT32, SIZE)).addOutput(port("z", OnnxTensor.FLOAT32, SIZE)));
        var exported = directory.resolve("if.onnx");
        Onnx.write(exported, model);
        var conditional = node(readGraph(exported), "If");
        assertEquals(List.of("condition"), conditional.getInputList());
        assertEquals(2, conditional.getOutputCount());
        var thenGraph = attribute(conditional, "then_branch").getG();
        assertEquals(0, thenGraph.getInputCount());
        assertEquals(2, thenGraph.getOutputCount());
        var dropouts = thenGraph.getNodeList().stream().filter(n -> n.getOpType().equals("Dropout")).toList();
        assertEquals(2, dropouts.size());
        dropouts.forEach(OnnxDropoutTest::assertSeed);
        var reimported = Onnx.read(exported);
        var x = data();
        var skip = List.of(mode(false), x);
        var run = List.of(mode(true), x);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (var artifact : List.of(model, reimported)) {
                    try (var session = execution.load(artifact).compileInference()) {
                        var initial = session.snapshot();
                        assertValues(List.of(x, x), session.run(skip), provider);
                        assertArrayEquals(rng(initial), rng(session.snapshot()), provider);
                        var actual = session.run(run);
                        assertEquals(2, actual.size(), provider);
                        for (var output : actual) OnnxConformance.compareTrainingDropout(x, 0.5f, List.of(output));
                        assertFalse(Arrays.equals(actual.get(0).toByteArray(), actual.get(1).toByteArray()), provider);
                        var after = rng(session.snapshot());
                        assertAdvance(rng(initial), after, 2 * SIZE, provider);
                        assertValues(List.of(x, x), session.run(skip), provider);
                        assertArrayEquals(after, rng(session.snapshot()), provider);
                        session.restore(initial);
                        assertValues(actual, session.run(run), provider);
                    }
                }
            }
        }
    }

    @Test void scanThreadsRandomStateWithoutExportingAnExtraCarry() throws Exception {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(port("chunk", OnnxTensor.FLOAT32, SIZE))
                .addNode(seededDropout(List.of("chunk", "", "training"), "masked", "kept"))
                .addOutput(port("masked", OnnxTensor.FLOAT32, SIZE))
                .addOutput(port("kept", OnnxTensor.BOOL, SIZE));
        var scan = NodeProto.newBuilder().setOpType("Scan").addInput("x").addOutput("y").addOutput("mask")
                .addAttribute(AttributeProto.newBuilder().setName("num_scan_inputs").setType(AttributeProto.AttributeType.INT).setI(1))
                .addAttribute(branch("body", body));
        var graph = GraphProto.newBuilder().setName("scan_dropout")
                .addInput(port("x", OnnxTensor.FLOAT32, 3, SIZE)).addInput(port("training", OnnxTensor.BOOL))
                .addNode(scan).addOutput(port("y", OnnxTensor.FLOAT32, 3, SIZE)).addOutput(port("mask", OnnxTensor.BOOL, 3, SIZE));
        var original = importGraph(17, graph);
        var file = directory.resolve("scan.onnx");
        Onnx.write(file, original);
        var exported = node(readGraph(file), "Scan");
        assertEquals(1, exported.getInputCount());
        assertEquals(2, exported.getOutputCount());
        var exportedBody = attribute(exported, "body").getG();
        assertEquals(1, exportedBody.getInputCount());
        assertEquals(2, exportedBody.getOutputCount());
        assertSeed(node(exportedBody, "Dropout"));
        var reimported = Onnx.read(file);
        var data = new float[3 * SIZE];
        Arrays.fill(data, 4f);
        var arguments = List.of(HostValue.floats(Shape.of(3, SIZE), data), mode(true));
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                List<HostValue> expected = null;
                for (var model : List.of(original, reimported)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var before = rng(session.snapshot());
                        var result = session.run(arguments);
                        assertAdvance(before, rng(session.snapshot()), data.length, provider);
                        if (expected != null) assertValues(expected, result, provider);
                        expected = result;
                        var mask = result.getLast().toByteArray();
                        var values = result.getFirst().toFloatArray();
                        assertFalse(Arrays.equals(mask, 0, SIZE, mask, SIZE, 2 * SIZE), provider);
                        for (int i = 0; i < values.length; i++) assertEquals(mask[i] == 1 ? 8f : 0f, values[i], provider);
                    }
                }
            }
        }
    }

    @Test void loopAdvancesOnlyForIterationsThatActuallyExecute() throws Exception {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(port("iteration", OnnxTensor.INT64)).addInput(port("active", OnnxTensor.BOOL))
                .addInput(port("previous", OnnxTensor.FLOAT32, SIZE))
                .addNode(seededDropout(List.of("x", "", "training"), "next"))
                .addNode(NodeProto.newBuilder().setOpType("Identity").addInput("active").addOutput("continue"))
                .addOutput(port("continue", OnnxTensor.BOOL)).addOutput(port("next", OnnxTensor.FLOAT32, SIZE));
        var graph = GraphProto.newBuilder().setName("loop_dropout")
                .addInput(port("x", OnnxTensor.FLOAT32, SIZE)).addInput(port("training", OnnxTensor.BOOL))
                .addInput(port("trips", OnnxTensor.INT64)).addOutput(port("y", OnnxTensor.FLOAT32, SIZE))
                .addNode(NodeProto.newBuilder().setOpType("Loop").addAllInput(List.of("trips", "", "x"))
                        .addOutput("y").addAttribute(branch("body", body)));
        var original = importGraph(17, graph);
        var file = directory.resolve("loop.onnx");
        Onnx.write(file, original);
        var reimported = Onnx.read(file);
        var data = data();
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                List<HostValue> expected = null;
                for (var model : List.of(original, reimported)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var before = rng(session.snapshot());
                        assertValues(List.of(data), session.run(List.of(data, mode(true), HostValue.longs(Shape.scalar(), 0))), provider);
                        assertAdvance(before, rng(session.snapshot()), 0, provider);
                        var result = session.run(List.of(data, mode(true), HostValue.longs(Shape.scalar(), 2)));
                        assertAdvance(before, rng(session.snapshot()), 2 * SIZE, provider);
                        if (expected != null) assertValues(expected, result, provider);
                        expected = result;
                    }
                }
            }
        }
    }

    private ModelArtifact importGraph(int opset, GraphProto.Builder graph) throws IOException {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(opset == 7 ? 3 : 8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(source);
    }

    private static GraphProto readGraph(Path file) throws IOException {
        return ModelProto.parseFrom(Files.readAllBytes(file)).getGraph();
    }

    private static NodeProto node(GraphProto graph, String op) {
        return graph.getNodeList().stream().filter(value -> value.getOpType().equals(op)).findFirst().orElseThrow();
    }

    private static AttributeProto attribute(NodeProto node, String name) {
        return node.getAttributeList().stream().filter(value -> value.getName().equals(name)).findFirst().orElseThrow();
    }

    private static void assertSeed(NodeProto dropout) {
        assertEquals("", dropout.getDomain());
        var seed = attribute(dropout, "seed");
        assertEquals(AttributeProto.AttributeType.INT, seed.getType());
        assertEquals(SEED, seed.getI());
    }

    private static NodeProto.Builder seededDropout(List<String> inputs, String... outputs) {
        return NodeProto.newBuilder().setOpType("Dropout").addAllInput(inputs).addAllOutput(List.of(outputs))
                .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeProto.AttributeType.INT).setI(SEED));
    }

    private static AttributeProto.Builder branch(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.GRAPH).setG(graph);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, long... dims) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number).getShapeBuilder();
        for (long dimension : dims) shape.addDimBuilder().setDimValue(dimension);
        return info;
    }

    private static HostValue data() {
        var lanes = new float[SIZE];
        for (int i = 1; i < SIZE; i++) lanes[i] = i % 2 == 0 ? i : -i;
        return HostValue.floats(VECTOR, lanes);
    }

    private static List<HostValue> inputs(HostValue data, double ratio, boolean training) {
        return List.of(data, HostValue.doubles(Shape.scalar(), ratio), mode(training));
    }

    private static HostValue mode(boolean training) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()), new byte[]{(byte) (training ? 1 : 0)});
    }

    private static long[] rng(StateSnapshot snapshot) {
        var entries = snapshot.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).toList();
        assertEquals(1, entries.size());
        var entry = entries.getFirst();
        assertEquals(RNG, entry.descriptor());
        return snapshot.data(entry.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
    }

    private static void assertAdvance(long[] before, long[] after, int samples, String context) {
        assertArrayEquals(new long[]{before[0], before[1] + samples}, after, context);
    }

    private static void assertIdentity(HostValue x, List<HostValue> actual, String context) {
        var mask = new byte[SIZE];
        Arrays.fill(mask, (byte) 1);
        assertValues(List.of(x, HostValue.copyOf(MASK, mask)), actual, context);
    }

    private static void assertValues(List<HostValue> expected, List<HostValue> actual, String context) {
        assertEquals(expected.stream().map(HostValue::descriptor).toList(), actual.stream().map(HostValue::descriptor).toList(), context);
        for (int i = 0; i < expected.size(); i++)
            assertArrayEquals(expected.get(i).toByteArray(), actual.get(i).toByteArray(), context + " output " + i);
    }
}
