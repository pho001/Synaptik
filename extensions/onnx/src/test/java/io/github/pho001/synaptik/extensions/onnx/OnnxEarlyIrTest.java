package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class OnnxEarlyIrTest {
    @TempDir Path directory;

    @Test void importsImplicitOpsetOneWeightsAndAttributesAndExportsModernOnnx() throws Exception {
        for (int version : List.of(1, 2)) {
            var alpha = AttributeProto.newBuilder().setName("alpha").setF(.25f);
            if (version == 2) alpha.setType(AttributeType.FLOAT);
            var input = directory.resolve("ir" + version + ".onnx");
            Files.write(input, model(version, alpha).build().toByteArray());
            var saved = directory.resolve("ir" + version + ".synmodel");
            Artifacts.save(saved, Onnx.read(input));
            var restored = Artifacts.loadCurrent(saved);
            var exported = directory.resolve("modern" + version + ".onnx");
            Onnx.write(exported, restored);
            for (String backend : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                    for (var model : List.of(restored, Onnx.read(exported))) {
                        assertEquals(List.of("x"), model.program().inputNames());
                        assertTrue(model.program().inputDefaults().isEmpty());
                        try (var session = Execution.on(runtime).load(model).compileInference()) {
                            var got = session.run(List.of(HostValue.floats(Shape.of(2), -8, 4)));
                            assertArrayEquals(new float[] {-1, 7}, got.getFirst().toFloatArray());
                        }
                    }
                }
            }
            OnnxConformance.checkEarlyIrRoundTrip(version, input, exported);
        }
    }

    @Test void rejectsModernOpsetImportsAndInvalidHistoricalAttributePayloads() throws Exception {
        var path = directory.resolve("invalid.onnx");
        var alpha = AttributeProto.newBuilder().setName("alpha").setF(.25f);
        var modernScope = model(1, alpha).addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17));
        Files.write(path, modernScope.build().toByteArray());
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(path)).getMessage().contains("implicit default opset 1"));
        Files.write(path, model(2, alpha).build().toByteArray());
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(path)).getMessage().contains("requires an attribute type"));
        Files.write(path, model(1, alpha.setI(3)).build().toByteArray());
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(path)).getMessage().contains("more than one payload"));
    }

    private static ModelProto.Builder model(int ir, AttributeProto.Builder alpha) {
        var type = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var graph = GraphProto.newBuilder().setName("historical")
                .addInput(OnnxExport.valueInfo("x", type)).addInput(OnnxExport.valueInfo("bias", type))
                .addInitializer(TensorProto.newBuilder().setName("bias").setDataType(OnnxTensor.FLOAT32.number)
                        .addDims(2).addAllFloatData(List.of(1f, 3f)))
                .addNode(NodeProto.newBuilder().setOpType("LeakyRelu").addInput("x").addOutput("activation").addAttribute(alpha))
                .addNode(NodeProto.newBuilder().setOpType("Add").addInput("activation").addInput("bias").addOutput("y"))
                .addOutput(OnnxExport.valueInfo("y", type));
        return ModelProto.newBuilder().setIrVersion(ir).setGraph(graph);
    }
}
