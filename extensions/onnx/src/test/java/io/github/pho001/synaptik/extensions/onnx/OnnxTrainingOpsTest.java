package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxTrainingOpsTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape VECTOR = Shape.of(2);

    @TempDir Path directory;

    @Test void mixedVariadicTuplesPreserveEveryWireResultThroughExport() throws Exception {
        var adaOutputs = List.of("ada_x32", "ada_x64", "ada_h32", "ada_h64");
        var adamOutputs = List.of("adam_x32", "adam_x64", "adam_v32", "adam_v64", "adam_h32", "adam_h64");
        var nesterovOutputs = List.of("nesterov_x32", "nesterov_x64", "nesterov_v32", "nesterov_v64");
        var standardOutputs = List.of("standard_x32", "standard_x64", "standard_v32", "standard_v64");
        var outputGroups = List.of(adaOutputs, adamOutputs, nesterovOutputs, standardOutputs);
        var inputs = List.of("rate", "step", "x32", "x64", "g32", "g64", "v32", "v64", "h32", "h64");
        var values = List.of(HostValue.floats(SCALAR, 0.125f), HostValue.longs(SCALAR, 0),
                HostValue.floats(VECTOR, 2, -3), HostValue.doubles(VECTOR, 4, -1.5),
                HostValue.floats(SCALAR, -0.5f), HostValue.doubles(SCALAR, 1e-8),
                HostValue.floats(VECTOR, 0.5f, -0.25f), HostValue.doubles(VECTOR, 0, 0.001),
                HostValue.floats(VECTOR, 3, 0.25f), HostValue.doubles(VECTOR, 0, 0.25));
        var graph = GraphProto.newBuilder().setName("mixed_functional_optimizers");
        for (int i = 0; i < inputs.size(); i++) graph.addInput(valueInfo(inputs.get(i), values.get(i).descriptor()));
        graph.addNode(node("Adagrad", adaOutputs).addAllInput(inputs.subList(0, 6)).addInput("h32").addInput("h64"));
        graph.addNode(node("Adam", adamOutputs).addAllInput(inputs));
        graph.addNode(momentum("nesterov", inputs.subList(0, 8), nesterovOutputs));
        graph.addNode(momentum("standard", inputs.subList(0, 8), standardOutputs));
        for (var names : outputGroups) {
            for (int i = 0; i < names.size(); i++) graph.addOutput(valueInfo(names.get(i), values.get(2 + i % 2).descriptor()));
        }
        var source = directory.resolve("mixed.onnx");
        var exported = directory.resolve("exported.onnx");
        var proto = ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("").setVersion(17))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build();
        Files.write(source, proto.toByteArray());
        var imported = Onnx.read(source);
        Onnx.write(exported, imported);
        var reimported = Onnx.read(exported);
        var nativeFile = directory.resolve("updates.synmodel");
        var names = outputGroups.stream().flatMap(List::stream).toList();
        Artifacts.save(nativeFile, nativeUpdates(values, inputs, names));
        var authored = Artifacts.load(nativeFile);
        var portable = directory.resolve("authored.onnx");
        Onnx.write(portable, authored);
        var models = List.of(imported, reimported, authored, Onnx.read(portable));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : models) {
                    assertEquals(names, artifact.program().outputNames());
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        for (long step : new long[]{0, 3}) {
                            var batch = new ArrayList<>(values);
                            batch.set(1, HostValue.longs(SCALAR, step));
                            var outputs = session.run(batch);
                            assertEquals(names.size(), outputs.size());
                            assertTuple(outputs, names, 0, DataType.FLOAT32, step, new double[]{2, -3},
                                    -0.5, new double[]{0.5, -0.25}, new double[]{3, 0.25});
                            assertTuple(outputs, names, 1, DataType.FLOAT64, step, new double[]{4, -1.5},
                                    1e-8, new double[]{0, 0.001}, new double[]{0, 0.25});
                        }
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(portable, "native-optimizer-transitions");
    }

    private static ModelArtifact nativeUpdates(List<HostValue> sample, List<String> names, List<String> results) {
        var x = sample.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var history = new ArrayList<FunctionalOptimizers.Input>();
        var velocity = new ArrayList<FunctionalOptimizers.Input>();
        var moments = new ArrayList<FunctionalOptimizers.AdamInput>();
        for (int lane = 0; lane < 2; lane++) {
            var p = x.get(2 + lane);
            var g = x.get(4 + lane);
            var v = x.get(6 + lane);
            var h = x.get(8 + lane);
            history.add(new FunctionalOptimizers.Input(p, g, h));
            velocity.add(new FunctionalOptimizers.Input(p, g, v));
            moments.add(new FunctionalOptimizers.AdamInput(p, g, v, h));
        }
        var ada = new FunctionalOptimizers.Adagrad(0, 1e-6f, 0).apply(x.getFirst(), x.get(1), history);
        var adam = new FunctionalOptimizers.Adam(.9f, .999f, 1e-6f, 0, 0).apply(x.getFirst(), x.get(1), moments);
        var nesterov = new FunctionalOptimizers.Momentum(.5f, .25f, .125f, FunctionalOptimizers.MomentumMode.NESTEROV)
                .apply(x.getFirst(), x.get(1), velocity);
        var standard = new FunctionalOptimizers.Momentum(.5f, .25f, .125f, FunctionalOptimizers.MomentumMode.STANDARD)
                .apply(x.getFirst(), x.get(1), velocity);
        var outputs = List.of(ada.get(0).parameter(), ada.get(1).parameter(), ada.get(0).history(), ada.get(1).history(),
                adam.get(0).parameter(), adam.get(1).parameter(), adam.get(0).firstMoment(), adam.get(1).firstMoment(),
                adam.get(0).secondMoment(), adam.get(1).secondMoment(),
                nesterov.get(0).parameter(), nesterov.get(1).parameter(), nesterov.get(0).history(), nesterov.get(1).history(),
                standard.get(0).parameter(), standard.get(1).parameter(), standard.get(0).history(), standard.get(1).history());
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(x), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(names, results);
        return new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
    }

    @Test void rejectsHeterogeneousOperandsWithinAnAdamTuple() {
        var fp32 = Tensor.input(DataType.FLOAT32, SCALAR);
        var fp64 = Tensor.input(DataType.FLOAT64, SCALAR);
        var step = Tensor.input(DataType.INT64, SCALAR);
        var node = node("Adam", List.of("x_new", "v_new", "h_new"))
                .addAllInput(List.of("rate", "step", "parameter", "gradient", "first", "second")).build();
        var plan = OnnxTrainingOps.decode(node, 1);
        assertThrows(IllegalArgumentException.class, () -> plan.lower(List.of(fp32, step, fp64, fp32, fp64, fp64), null));
    }

    private static void assertTuple(List<HostValue> outputs, List<String> names, int tuple, DataType dtype, long step,
                                    double[] parameters, double gradient, double[] momentum, double[] square) {
        double epsilon = 1e-6f, alpha = 0.9f, beta = 0.999f;
        double adjusted = step == 0 ? 0.125 : 0.125 * Math.sqrt(1 - Math.pow(beta, step)) / (1 - Math.pow(alpha, step));
        var expected = new double[9][parameters.length];
        for (int j = 0; j < parameters.length; j++) {
            double x = parameters[j];
            double adaSquare = square[j] + Math.pow(gradient, 2);
            double first = alpha * momentum[j] + (1 - alpha) * gradient;
            double second = beta * square[j] + (1 - beta) * Math.pow(gradient, 2);
            double regularized = gradient + 0.125 * x;
            double velocity = 0.5 * momentum[j] + (step == 0 ? 1 : .25) * regularized;
            expected[0][j] = x - 0.125 * gradient / (Math.sqrt(adaSquare) + epsilon);
            expected[1][j] = adaSquare;
            expected[2][j] = x - adjusted * first / (Math.sqrt(second) + epsilon);
            expected[3][j] = first;
            expected[4][j] = second;
            expected[5][j] = x - 0.125 * (regularized + 0.5 * velocity);
            expected[6][j] = velocity;
            expected[7][j] = x - 0.125 * velocity;
            expected[8][j] = velocity;
        }
        for (int i = 0; i < expected.length; i++) {
            int port = 2 * i + tuple;
            var output = outputs.get(port);
            String context = names.get(port) + " at T=" + step;
            assertEquals(dtype, output.descriptor().dataType(), context);
            assertEquals(VECTOR, output.descriptor().shape(), context);
            if (dtype == DataType.FLOAT32) {
                assertArrayEquals(new float[]{(float) expected[i][0], (float) expected[i][1]}, output.toFloatArray(), 5e-7f, context);
            } else {
                assertArrayEquals(expected[i], output.toDoubleArray(), 1e-13, context);
            }
        }
    }

    private static NodeProto.Builder momentum(String mode, List<String> inputs, List<String> outputs) {
        return node("Momentum", outputs).addAllInput(inputs)
                .addAttribute(real("alpha", 0.5f)).addAttribute(real("beta", 0.25f))
                .addAttribute(real("norm_coefficient", 0.125f))
                .addAttribute(AttributeProto.newBuilder().setName("mode").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8(mode)));
    }

    private static NodeProto.Builder node(String operator, List<String> outputs) {
        return NodeProto.newBuilder().setDomain(TRAINING).setOpType(operator).addAllOutput(outputs);
    }

    private static AttributeProto.Builder real(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOAT).setF(value);
    }
}
