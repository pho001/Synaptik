package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxSeluTest {
    @TempDir Path directory;

    @ParameterizedTest
    @CsvSource({"1, FLOAT64", "6, FLOAT64", "21, FLOAT16", "22, BFLOAT16", "28, FLOAT32"})
    void infiniteCoefficientsFollowTheImportedSchema(int opset, DataType type) throws Exception {
        double inf = Double.POSITIVE_INFINITY, nan = Double.NaN;
        boolean narrow = type == DataType.FLOAT16 || type == DataType.BFLOAT16;
        float infiniteAfterCast = narrow ? Float.MAX_VALUE : Float.POSITIVE_INFINITY;
        // exp(-tiny) rounds to one in the input dtype, so infinite gamma multiplies zero.
        double tiny = narrow ? 0x1p-14 : 0x1p-60;
        var x = HostValue.fromNestedArray(type, new double[]{-inf, -1, -tiny, -0.0, +0.0, 1, inf, nan});
        record Case(String name, float alpha, float gamma, double[] expected) {}
        double zero = opset < 6 ? nan : 0.0;
        var cases = List.of(
                new Case("alpha", infiniteAfterCast, 2, new double[]{nan, nan, nan, -zero, zero, 2, inf, nan}),
                new Case("gamma", 2, -infiniteAfterCast, new double[]{inf, inf, nan, nan, nan, -inf, -inf, nan}),
                new Case("both", -infiniteAfterCast, infiniteAfterCast, new double[]{nan, nan, nan, nan, nan, inf, inf, nan}),
                new Case("nanAlpha", Float.NaN, 2, new double[]{nan, nan, nan, -zero, zero, 2, inf, nan}),
                new Case("nanGamma", 2, Float.NaN, new double[]{nan, nan, nan, nan, nan, nan, nan, nan}));
        var graph = GraphProto.newBuilder().setName("selu").addInput(OnnxExport.valueInfo("x", x.descriptor()));
        for (var c : cases) {
            graph.addNode(NodeProto.newBuilder().setOpType("Selu").addInput("x").addOutput(c.name())
                    .addAttribute(attribute("alpha", c.alpha())).addAttribute(attribute("gamma", c.gamma())));
            graph.addOutput(OnnxExport.valueInfo(c.name(), x.descriptor()));
        }
        var path = directory.resolve("selu.onnx");
        Files.write(path, ModelProto.newBuilder().setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).setGraph(graph).build().toByteArray());
        var model = Onnx.read(path);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var outputs = session.run(List.of(x));
                for (int i = 0; i < cases.size(); i++) {
                    var value = outputs.get(i);
                    assertEquals(x.descriptor(), value.descriptor());
                    var bytes = value.data().asByteBuffer().order(ByteOrder.nativeOrder());
                    for (double expected : cases.get(i).expected())
                        assertEquals(expected, OnnxConformance.floating(OnnxTensor.of(type), bytes), provider + " " + cases.get(i).name());
                }
            }
        }
    }

    private static AttributeProto.Builder attribute(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.FLOAT).setF(value);
    }
}
