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
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.RecurrentScan;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.ops.RecurrentOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxRecurrentTest {
    @TempDir Path directory;

    @Test void symbolicReverseRecurrenceMasksEmptyPrefixesAndChecksLengthsAfterRoundTrip() throws Exception {
        var graph = GraphProto.newBuilder().setName("symbolic_rnn")
                .addInput(port("X", OnnxTensor.FLOAT32, "B", "T", "F"))
                .addInput(port("W", OnnxTensor.FLOAT32, "WeightDirections", "WeightGates", "WeightFeatures"))
                .addInput(port("R", OnnxTensor.FLOAT32, "StateDirections", "StateGates", "HiddenWidth"))
                .addInput(port("lengths", OnnxTensor.INT32, "LengthBatch"))
                .addInput(port("initial", OnnxTensor.FLOAT32, "StateBatch", 1, 1))
                .addNode(NodeProto.newBuilder().setOpType("RNN").addAllInput(List.of("X", "W", "R", "", "lengths", "initial"))
                        .addOutput("Y").addOutput("H")
                        .addAttribute(attr("hidden_size", AttributeProto.AttributeType.INT).setI(1))
                        .addAttribute(attr("layout", AttributeProto.AttributeType.INT).setI(1))
                        .addAttribute(attr("direction", AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8("reverse")))
                        .addAttribute(attr("activations", AttributeProto.AttributeType.STRINGS).addStrings(ByteString.copyFromUtf8("Affine")))
                        .addAttribute(attr("activation_alpha", AttributeProto.AttributeType.FLOATS).addFloats(1)))
                .addOutput(port("Y", OnnxTensor.FLOAT32, "B", "T", 1, 1))
                .addOutput(port("H", OnnxTensor.FLOAT32, "B", 1, 1));
        var source = directory.resolve("rnn.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(14)).build().toByteArray());
        var model = Onnx.read(source);
        var use = ModelRevision.open(model).authoredSource().orElseThrow().structure().children().getFirst();
        assertEquals("PackedRNN", use.layer().kind());
        assertEquals("REVERSE", use.attributes().get("direction"));
        assertEquals("BATCH_MAJOR", use.attributes().get("layout"));
        assertEquals(List.of("data", "inputWeights", "recurrentWeights", "lengths", "initialHidden"),
                use.children().getFirst().children().stream().map(child -> child.attributes().get("role")).toList());
        var exported = directory.resolve("export.onnx");
        Onnx.write(exported, model);
        var models = List.of(model, Onnx.read(exported));

        float nan = Float.NaN;
        var data = HostValue.floats(Shape.of(2, 3, 2), 4, 1, 1, 3, nan, nan, nan, nan, nan, nan, nan, nan);
        var w = HostValue.floats(Shape.of(1, 1, 2), 1, -1);
        var r = HostValue.floats(Shape.of(1, 1, 1), 1);
        var initial = HostValue.floats(Shape.of(2, 1, 1), 10, nan);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : models) {
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        var result = session.run(List.of(data, w, r, HostValue.ints(Shape.of(2), 2, 0), initial));
                        assertOutput(result.get(0), Shape.of(2, 3, 1, 1), 11, 8, 0, 0, 0, 0);
                        assertOutput(result.get(1), Shape.of(2, 1, 1), 11, 0);
                        var empty = session.run(List.of(HostValue.floats(Shape.of(2, 0, 2)), w, r,
                                HostValue.ints(Shape.of(2), 0, 0), initial));
                        assertOutput(empty.get(0), Shape.of(2, 0, 1, 1));
                        assertOutput(empty.get(1), Shape.of(2, 1, 1), 0, 0);
                        var emptyX = HostValue.floats(Shape.of(2, 0, 2));
                        var emptyLengths = HostValue.ints(Shape.of(2), 0, 0);
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(emptyX, HostValue.floats(Shape.of(1, 2, 1), 1, -1), r, emptyLengths, initial)));
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(emptyX, w, r, HostValue.ints(Shape.of(1), 0), initial)));
                        for (int length : List.of(-1, 4)) {
                            var invalid = assertThrows(IllegalArgumentException.class, () -> session.run(
                                    List.of(data, w, r, HostValue.ints(Shape.of(2), length, 0), initial)));
                            assertTrue(invalid.getMessage().contains("Index is outside its data axis"), invalid::getMessage);
                        }
                    }
                }
            }
        }
    }

    @Test void bidirectionalRnnConsumesCompactParametersAndAcceptsHistoricalDirectionIndexing() throws Exception {
        var graph = GraphProto.newBuilder().setName("rnn_activation_parameters")
                .addInput(port("X", OnnxTensor.FLOAT32, 1, 1, 1))
                .addInput(port("W", OnnxTensor.FLOAT32, 2, 1, 1))
                .addInput(port("R", OnnxTensor.FLOAT32, 2, 1, 1));
        for (boolean compact : List.of(true, false)) {
            String output = compact ? "compact" : "indexed";
            graph.addNode(NodeProto.newBuilder().setOpType("RNN").addAllInput(List.of("X", "W", "R"))
                            .addOutput("").addOutput(output).addAttribute(strings("activations", "Relu", "Affine"))
                            .addAttribute(attr("direction", AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8("bidirectional")))
                            .addAttribute(compact ? floats("activation_alpha", 2) : floats("activation_alpha", 99, 2))
                            .addAttribute(compact ? floats("activation_beta", 1) : floats("activation_beta", 99, 1)))
                    .addOutput(port(output, OnnxTensor.FLOAT32, 2, 1, 1));
        }
        var model = roundTrip(importGraph(graph, 7));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var actual = session.run(List.of(HostValue.floats(Shape.of(1, 1, 1), 1),
                    HostValue.floats(Shape.of(2, 1, 1), 1, 1), HostValue.floats(Shape.of(2, 1, 1), 0, 0)));
            assertOutput(actual.get(0), Shape.of(2, 1, 1), 1, 3);
            assertOutput(actual.get(1), Shape.of(2, 1, 1), 1, 3);
        }
    }

    @Test void omittedLengthsTreatStaticAndSymbolicZeroTimeAsAnEmptyPrefix() throws Exception {
        for (Object time : List.of(0, "T")) {
            var graph = GraphProto.newBuilder().setName("empty_time")
                    .addInput(port("X", OnnxTensor.FLOAT32, time, 1, 1))
                    .addInput(port("W", OnnxTensor.FLOAT32, 1, 1, 1))
                    .addInput(port("R", OnnxTensor.FLOAT32, 1, 1, 1))
                    .addInput(port("initial", OnnxTensor.FLOAT32, 1, 1, 1))
                    .addNode(NodeProto.newBuilder().setOpType("RNN").addAllInput(List.of("X", "W", "R", "", "", "initial"))
                            .addOutput("").addOutput("H").addAttribute(strings("activations", "Affine"))
                            .addAttribute(floats("activation_alpha", 1)))
                    .addOutput(port("H", OnnxTensor.FLOAT32, 1, 1, 1));
            var model = roundTrip(importGraph(graph, 7));
            var weight = HostValue.floats(Shape.of(1, 1, 1), 2);
            var hiddenWeight = HostValue.floats(Shape.of(1, 1, 1), 1);
            var initial = HostValue.floats(Shape.of(1, 1, 1), 9);
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                assertOutput(session.run(List.of(HostValue.floats(Shape.of(0, 1, 1)), weight, hiddenWeight, initial))
                        .getFirst(), Shape.of(1, 1, 1), 0);
                if (time instanceof String)
                    assertOutput(session.run(List.of(HostValue.floats(Shape.of(1, 1, 1), 3), weight, hiddenWeight, initial))
                            .getFirst(), Shape.of(1, 1, 1), 15);
            }
        }
    }

    @Test void bidirectionalLstmInfersHiddenSizeAndConsumesCompactActivationParametersInGateOrder() throws Exception {
        var recurrence = NodeProto.newBuilder().setOpType("LSTM")
                .addAllInput(List.of("X", "W", "R", "B", "", "", "initial_c"))
                .addAllOutput(List.of("", "H", "C"))
                .addAttribute(attr("layout", AttributeProto.AttributeType.INT).setI(1))
                .addAttribute(attr("direction", AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8("bidirectional")))
                .addAttribute(attr("clip", AttributeProto.AttributeType.FLOAT).setF(.25f))
                .addAttribute(strings("activations", "Sigmoid", "Affine", "Affine", "Affine", "Tanh", "Affine"))
                .addAttribute(floats("activation_alpha", 2, -1, .5f, 3))
                .addAttribute(floats("activation_beta", .25f, 1, .125f, -.5f));
        var graph = GraphProto.newBuilder().setName("lstm_activations")
                .addInput(port("X", OnnxTensor.FLOAT32, "Batch", 1, 1))
                .addInput(port("W", OnnxTensor.FLOAT32, 2, 4, 1))
                .addInput(port("R", OnnxTensor.FLOAT32, "Directions", "GateWidth", "Hidden"))
                .addInput(port("B", OnnxTensor.FLOAT32, 2, 8))
                .addInput(port("initial_c", OnnxTensor.FLOAT32, "StateBatch", 2, "StateWidth"))
                .addNode(recurrence)
                .addOutput(port("H", OnnxTensor.FLOAT32, "Batch", 2, 1))
                .addOutput(port("C", OnnxTensor.FLOAT32, "Batch", 2, 1));
        var model = importGraph(graph, 14);
        var revision = ModelRevision.open(model);
        var use = revision.authoredSource().orElseThrow().structure().children().getFirst();
        assertEquals("PackedLSTM", use.layer().kind());
        assertEquals("[0, 2, 3, 1]", use.attributes().get("gatePermutation"));
        assertEquals("BIDIRECTIONAL", use.attributes().get("direction"));
        assertEquals("0.25", use.attributes().get("clip"));
        assertEquals(List.of("finalHidden", "finalCell"),
                use.children().stream().map(child -> child.attributes().get("outputRole")).toList());
        assertEquals("initialCell", use.children().getFirst().children().getLast().attributes().get("role"));
        var path = directory.resolve("packed.synmodel");
        Artifacts.save(path, revision.withUseName(use.useId().orElseThrow(), "encoder").build(true).artifact());
        model = Artifacts.load(path);
        assertEquals("encoder", model.program().source().orElseThrow().structure().children().getFirst().layer().name());
        model = roundTrip(model);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var actual = session.run(List.of(HostValue.floats(Shape.of(1, 1, 1), 0),
                    HostValue.floats(Shape.of(2, 4, 1), new float[8]),
                    HostValue.floats(Shape.of(2, 4, 1), new float[8]),
                    HostValue.floats(Shape.of(2, 8), 0, 0, 0, .25f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                    HostValue.floats(Shape.of(1, 2, 1), 2, 4)));
            assertOutput(actual.get(0), Shape.of(1, 2, 1), -.1875f, .125f);
            assertOutput(actual.get(1), Shape.of(1, 2, 1), 1.375f, .5f);
        }
        var wrongHidden = recurrence.clone().addAttribute(attr("hidden_size", AttributeProto.AttributeType.INT).setI(2));
        var error = assertThrows(IOException.class, () -> importGraph(graph.clone().setNode(0, wrongHidden), 14));
        assertTrue(error.getMessage().contains("Input weights must have dtype"), error::getMessage);
    }

    @Test void gruOneRequiresThePositionalTerminalOutputButLaterVersionsAllowSequenceOnly() throws Exception {
        var terminal = NodeProto.newBuilder().setOpType("GRU").addAllInput(List.of("X", "W", "R"))
                .addOutput("").addOutput("H")
                .addAttribute(attr("direction", AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8("foward")));
        var graph = GraphProto.newBuilder().setName("gru_outputs")
                .addInput(port("X", OnnxTensor.FLOAT32, 1, 1, 1))
                .addInput(port("W", OnnxTensor.FLOAT32, 1, 3, 1))
                .addInput(port("R", OnnxTensor.FLOAT32, 1, 3, 1))
                .addNode(terminal).addOutput(port("H", OnnxTensor.FLOAT32, 1, 1, 1));
        var gru = importGraph(graph, 1).program();
        assertEquals(List.of("H"), gru.outputNames());
        var use = gru.source().orElseThrow().structure().children().getFirst();
        assertEquals("PackedGRU", use.layer().kind());
        assertEquals("TIME_MAJOR", use.attributes().get("layout"));
        assertEquals("[1, 0, 2]", use.attributes().get("gatePermutation"));
        assertEquals("finalHidden", use.attributes().get("outputRole"));
        var sequence = terminal.clone().clearOutput().clearAttribute().addOutput("Y");
        graph.setNode(0, sequence).setOutput(0, port("Y", OnnxTensor.FLOAT32, 1, 1, 1, 1));
        var error = assertThrows(IOException.class, () -> importGraph(graph, 1));
        assertTrue(error.getMessage().contains("GRU@1 requires Y_h"), error::getMessage);
        for (int opset : List.of(3, 7))
            assertEquals(List.of("Y"), importGraph(graph, opset).program().outputNames());
    }

    @Test void recurrentThresholdIncludesEqualityAndEluRetainsSmallNegativeValues() throws Exception {
        var graph = GraphProto.newBuilder().setName("rnn_activation_edges")
                .addInput(port("X", OnnxTensor.FLOAT32, 1, 3, 1))
                .addInput(port("W", OnnxTensor.FLOAT32, 1, 1, 1))
                .addInput(port("R", OnnxTensor.FLOAT32, 1, 1, 1));
        for (String activation : List.of("ThresholdedRelu", "Elu"))
            graph.addNode(NodeProto.newBuilder().setOpType("RNN").addAllInput(List.of("X", "W", "R"))
                            .addOutput("").addOutput(activation).addAttribute(strings("activations", activation)))
                    .addOutput(port(activation, OnnxTensor.FLOAT32, 1, 3, 1));
        var model = roundTrip(importGraph(graph, 22));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            float tiny = -0x1.0p-30f;
            var actual = session.run(List.of(HostValue.floats(Shape.of(1, 3, 1), tiny, 1, Float.NaN),
                    HostValue.floats(Shape.of(1, 1, 1), 1), HostValue.floats(Shape.of(1, 1, 1), 0)));
            assertOutput(actual.get(0), Shape.of(1, 3, 1), 0, 1, 0);
            assertOutput(actual.get(1), Shape.of(1, 3, 1), tiny, 1, Float.NaN);
        }
    }

    @Test void bfloat16IsGatedByOpsetAndRecurrentActivationUsesFloatAttributesWithoutNarrowing() throws Exception {
        var graph = GraphProto.newBuilder().setName("bf16_rnn")
                .addInput(port("X", OnnxTensor.BFLOAT16, 1, 1, 1))
                .addInput(port("W", OnnxTensor.BFLOAT16, 1, 1, 1))
                .addInput(port("R", OnnxTensor.BFLOAT16, 1, 1, 1))
                .addNode(NodeProto.newBuilder().setOpType("RNN").addAllInput(List.of("X", "W", "R"))
                        .addOutput("").addOutput("H").addAttribute(strings("activations", "Affine"))
                        .addAttribute(floats("activation_alpha", 1 + 0x1.0p-9f))
                        .addAttribute(floats("activation_beta", -1)))
                .addOutput(port("H", OnnxTensor.BFLOAT16, 1, 1, 1));
        var error = assertThrows(IOException.class, () -> importGraph(graph, 14));
        assertTrue(error.getMessage().contains("Unsupported RNN dtype"), error::getMessage);
        var model = roundTrip(importGraph(graph, 22));
        var one = HostValue.fromNestedArray(DataType.BFLOAT16, new float[][][] {{{1}}});
        var zero = HostValue.fromNestedArray(DataType.BFLOAT16, new float[][][] {{{0}}});
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var actual = session.run(List.of(one, one, zero)).getFirst();
            assertEquals(one.descriptor(), actual.descriptor());
            assertArrayEquals(new short[]{0x3b00}, actual.data().toArray(ValueLayout.JAVA_SHORT_UNALIGNED));
        }
    }

    @Test void nativeRecurrentExportPreservesGateOrderAndLengthsInBothDirections() throws Exception {
        nativeRoundTrip(3);
    }

    @Test void nativeZeroTimeExportRetainsInitialStatesAndStillRejectsInvalidLengths() throws Exception {
        nativeRoundTrip(0);
    }

    @Test void preservesNativeGruUpdateOrderAndInactiveNegativeZero() throws Exception {
        var state = Shape.of(2, 1);
        var projection = Shape.of(2, 3);
        var weights = Shape.of(3, 1);
        var h = Tensor.input(DataType.FLOAT64, state);
        var x = Tensor.input(DataType.FLOAT64, projection);
        var r = Tensor.input(DataType.FLOAT64, weights);
        var valid = Tensor.input(DataType.BOOL, state);
        var result = RecurrentOps.gruStep(h, x, r, valid);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(result).withInputs(List.of(h, x, r, valid)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(
                List.of("hidden", "projection", "weights", "active"), List.of("next", "emission"));
        var path = directory.resolve("gru-cell.synmodel");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var model = Artifacts.load(path);
        var wire = directory.resolve("gru-cell.onnx");
        Onnx.write(wire, model);
        var reimport = Onnx.read(wire);

        var nan = Double.NaN;
        var inputs = List.of(HostValue.doubles(state, 0x1.0p-60, -0.0),
                HostValue.doubles(projection, 1, 64, 64, nan, nan, nan),
                HostValue.doubles(weights, 0, 0, 0), HostValue.copyOf(valid.descriptor(), new byte[]{1, 0}));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : List.of(model, reimport)) try (var session = Execution.on(runtime).load(candidate).compileInference()) {
                var actual = session.run(inputs);
                assertArrayEquals(HostValue.doubles(state, 0.0, -0.0).toByteArray(), actual.getFirst().toByteArray(), backend);
                assertArrayEquals(HostValue.doubles(state, 0.0, 0.0).toByteArray(), actual.getLast().toByteArray(), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-gru-cell");
    }

    private void nativeRoundTrip(int time) throws Exception {
        var x = Tensor.input(DataType.FLOAT32, Shape.of(time, 2, 1));
        var lengths = Tensor.input(DataType.INT64, Shape.of(2));
        var h = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        var c = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        var w1 = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        var r1 = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        var w3 = Tensor.input(DataType.FLOAT32, Shape.of(3, 1));
        var r3 = Tensor.input(DataType.FLOAT32, Shape.of(3, 1));
        var b3 = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var w4 = Tensor.input(DataType.FLOAT32, Shape.of(4, 1));
        var r4 = Tensor.input(DataType.FLOAT32, Shape.of(4, 1));
        var b4 = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var rnn = RecurrentScan.rnn(x, lengths, h, w1, r1, RecurrentDirection.FORWARD);
        var gru = RecurrentScan.gru(x, lengths, h, w3, r3, b3, RecurrentDirection.REVERSE);
        var lstm = RecurrentScan.lstm(x, lengths, h, c, w4, r4, b4, RecurrentDirection.REVERSE);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(rnn.outputs(), rnn.finalHidden(), gru.outputs(),
                        gru.finalHidden(), lstm.outputs(), lstm.finalHidden(), lstm.finalCell()))
                .withInputs(List.of(x, lengths, h, c, w1, r1, w3, r3, b3, w4, r4, b4)), schema, Map.of(), Map.of());
        var nativeModel = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("native.onnx");
        Onnx.write(file, nativeModel);
        var exported = ModelProto.parseFrom(Files.readAllBytes(file));
        assertEquals(22, exported.getOpsetImport(0).getVersion());
        var ops = exported.getGraph().getNodeList().stream().map(NodeProto::getOpType).toList();
        for (String op : List.of("RNN", "LSTM", "Scan")) assertEquals(time != 0, ops.contains(op), op);
        assertTrue(!ops.contains("GRU"));
        var imported = Onnx.read(file);
        float nan = Float.NaN;
        var sample = List.of(HostValue.floats(Shape.of(time, 2, 1), time == 0 ? new float[0] : new float[]{.25f, nan, -.5f, nan, nan, nan}),
                HostValue.longs(Shape.of(2), time == 0 ? 0 : 2, 0), HostValue.floats(Shape.of(2, 1), .7f, -.4f),
                HostValue.floats(Shape.of(2, 1), -.5f, 2), HostValue.floats(Shape.of(1, 1), 1.25f),
                HostValue.floats(Shape.of(1, 1), -.5f), HostValue.floats(Shape.of(3, 1), .25f, -1, 1.5f),
                HostValue.floats(Shape.of(3, 1), .5f, -.25f, .75f), HostValue.floats(Shape.of(3), 1, -.5f, .5f),
                HostValue.floats(Shape.of(4, 1), -.75f, 1, 1.25f, -.5f),
                HostValue.floats(Shape.of(4, 1), 2, .5f, -.25f, -.75f),
                HostValue.floats(Shape.of(4), .25f, -.125f, .75f, -.5f));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var original = Execution.on(runtime).load(nativeModel).compileInference();
                 var decoded = Execution.on(runtime).load(imported).compileInference()) {
                var expected = original.run(sample);
                var actual = decoded.run(sample);
                for (int i = 0; i < expected.size(); i++) {
                    assertEquals(expected.get(i).descriptor(), actual.get(i).descriptor());
                    assertArrayEquals(expected.get(i).toFloatArray(), actual.get(i).toFloatArray(), 1e-6f);
                }
                for (int i : List.of(1, 3, 5)) assertEquals(-.4f, actual.get(i).toFloatArray()[1]);
                assertEquals(2f, actual.get(6).toFloatArray()[1]);
                if (time == 0) {
                    assertOutput(actual.get(1), Shape.of(2, 1), .7f, -.4f);
                    assertOutput(actual.get(6), Shape.of(2, 1), -.5f, 2);
                }
                var invalid = new ArrayList<>(sample);
                invalid.set(1, HostValue.longs(Shape.of(2), 1L << 32, 0));
                assertThrows(IllegalArgumentException.class, () -> original.run(invalid));
                var error = assertThrows(IllegalArgumentException.class, () -> decoded.run(invalid));
                assertTrue(error.getMessage().contains("Index is outside its data axis"), error::getMessage);
            }
        }
    }

    private ModelArtifact importGraph(GraphProto.Builder graph, int opset) throws IOException {
        var file = directory.resolve("import.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(opset < 8 ? 3 : 10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        return Onnx.read(file);
    }

    private ModelArtifact roundTrip(ModelArtifact model) throws IOException {
        var file = directory.resolve("roundtrip.onnx");
        Onnx.write(file, model);
        return Onnx.read(file);
    }

    private static AttributeProto.Builder strings(String name, String... values) {
        var attribute = attr(name, AttributeProto.AttributeType.STRINGS);
        for (String value : values) attribute.addStrings(ByteString.copyFromUtf8(value));
        return attribute;
    }

    private static AttributeProto.Builder floats(String name, float... values) {
        var attribute = attr(name, AttributeProto.AttributeType.FLOATS);
        for (float value : values) attribute.addFloats(value);
        return attribute;
    }

    private static AttributeProto.Builder attr(String name, AttributeProto.AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, Object... axes) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (var axis : axes) {
            if (axis instanceof String symbol) shape.addDimBuilder().setDimParam(symbol);
            else shape.addDimBuilder().setDimValue(((Number) axis).longValue());
        }
        return port;
    }

    private static void assertOutput(HostValue value, Shape shape, float... expected) {
        assertEquals(shape, value.descriptor().shape());
        assertArrayEquals(expected, value.toFloatArray(), 0f);
    }
}
