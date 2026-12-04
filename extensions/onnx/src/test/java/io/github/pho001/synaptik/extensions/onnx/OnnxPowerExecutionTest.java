package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxPowerExecutionTest {
    @TempDir Path directory;

    @Test void preservesIntegerExponentParityBeyondDoublePrecision() throws Exception {
        var graph = GraphProto.newBuilder().setName("wide_exponents")
                .addInput(port("base", OnnxTensor.FLOAT64, 4, 1))
                .addInput(port("exponent", OnnxTensor.INT64, 1, 4))
                .addOutput(port("power", OnnxTensor.FLOAT64, 4, 4))
                .addNode(NodeProto.newBuilder().setOpType("Pow").addInput("base").addInput("exponent")
                        .addOutput("power"));
        var source = directory.resolve("power.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var model = Onnx.read(source);
        double inf = Double.POSITIVE_INFINITY;
        long even = 1L << 53, odd = even + 1;
        var base = HostValue.doubles(Shape.of(4, 1), -1, -0.0, -inf, -2);
        var exponent = HostValue.longs(Shape.of(1, 4), odd, even, -odd, -even);
        var expected = HostValue.doubles(Shape.of(4, 4),
                -1, 1, -1, 1,
                -0.0, 0.0, -inf, inf,
                -inf, inf, -0.0, 0.0,
                -inf, inf, -0.0, 0.0);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var actual = session.run(List.of(base, exponent)).getFirst();
                assertEquals(expected.descriptor(), actual.descriptor(), provider);
                assertArrayEquals(expected.toByteArray(), actual.toByteArray(), provider);
            }
        }
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return port;
    }
}
