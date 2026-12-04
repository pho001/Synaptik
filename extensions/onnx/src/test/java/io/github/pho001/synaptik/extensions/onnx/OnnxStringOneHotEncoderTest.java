package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxStringOneHotEncoderTest {
    private static final String ML = "ai.onnx.ml";
    private static final String FIRST = "🐈\0é";
    private static final String SECOND = "猫";
    private static final String UNMATCHED = "🐈\0e\u0301"; // No Unicode normalization.
    private static final List<ByteString> CATEGORIES = List.of(ByteString.copyFromUtf8(FIRST), ByteString.copyFromUtf8(SECOND));

    @TempDir Path directory;

    @Test void appendsCategoryAxisAndMatchesExactUtf8WithDefaultZeros() throws Exception {
        var inputShape = Shape.of(2, 2);
        var outputShape = Shape.of(2, 2, 2);
        var input = StringTensorValue.of(inputShape, List.of(SECOND, UNMATCHED, FIRST, SECOND));
        run(inputShape, outputShape, null, input, new float[]{0, 1, 0, 0, 1, 0, 0, 1});
    }

    @Test void strictZerosRejectsUnknownScalarCategory() throws Exception {
        var inputShape = Shape.scalar();
        var input = StringTensorValue.of(inputShape, List.of(FIRST));
        run(inputShape, Shape.of(2), 0L, input, new float[]{1, 0});
    }

    @Test void emptyInputRetainsAllAxes() throws Exception {
        var inputShape = Shape.of(2, 0);
        run(inputShape, Shape.of(2, 0, 2), 1L, StringTensorValue.of(inputShape, List.of()), new float[0]);
    }

    @Test void rejectsMalformedCategoriesAndZeros() throws Exception {
        var source = directory.resolve("invalid.onnx");
        var original = model(Shape.scalar(), Shape.of(2), 2L).toBuilder();
        Files.write(source, original.build().toByteArray());
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(source)).getMessage().contains("zeros must be 0 or 1"));
        var encoder = original.getGraphBuilder().getNodeBuilder(0);
        encoder.removeAttribute(1);
        encoder.getAttributeBuilder(0).setStrings(1, ByteString.copyFrom(new byte[]{(byte) 0xff}));
        Files.write(source, original.build().toByteArray());
        var failure = assertThrows(IOException.class, () -> Onnx.read(source));
        assertTrue(failure.getMessage().contains("Invalid payload for OneHotEncoder attribute: cats_strings"), failure::getMessage);
    }

    private void run(Shape inputShape, Shape outputShape, Long zeros, StringTensorValue input, float[] expected) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, model(inputShape, outputShape, zeros).toByteArray());
        var snapshot = directory.resolve("snapshot.synmodel");
        Artifacts.save(snapshot, Onnx.read(source));
        var artifact = Artifacts.loadCurrent(snapshot);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, artifact, Onnx.WeightStorage.EMBEDDED);
        var wire = ModelProto.parseFrom(Files.readAllBytes(exported));
        var node = wire.getGraph().getNodeList().stream()
                .filter(candidate -> candidate.getDomain().equals(ML) && candidate.getOpType().equals("OneHotEncoder"))
                .findFirst().orElseThrow();
        assertEquals(CATEGORIES, node.getAttributeList().stream().filter(a -> a.getName().equals("cats_strings"))
                .findFirst().orElseThrow().getStringsList());
        assertEquals(zeros == null ? 1L : zeros.longValue(), node.getAttributeList().stream()
                .filter(a -> a.getName().equals("zeros")).findFirst().orElseThrow().getI());
        var reimported = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var candidate : List.of(artifact, reimported)) {
                    try (var session = Execution.on(runtime).load(candidate).compileInference()) {
                        var output = (HostValue) session.runValues(List.of(input)).getFirst();
                        assertEquals(outputShape, output.descriptor().shape());
                        assertEquals(DataType.FLOAT32, output.descriptor().dataType());
                        assertArrayEquals(expected, output.toFloatArray(), 0f);
                        if (zeros != null && zeros == 0) {
                            var unknown = StringTensorValue.of(inputShape, List.of(UNMATCHED));
                            var error = assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(unknown)));
                            assertTrue(error.getMessage().contains("unknown category"));
                        }
                    }
                }
            }
        }
    }

    private static ModelProto model(Shape input, Shape output, Long zeros) {
        var encoder = NodeProto.newBuilder().setOpType("OneHotEncoder").setDomain(ML).addInput("X").addOutput("Y")
                .addAttribute(AttributeProto.newBuilder().setName("cats_strings").setType(AttributeType.STRINGS)
                        .addAllStrings(CATEGORIES));
        if (zeros != null) encoder.addAttribute(AttributeProto.newBuilder().setName("zeros").setType(AttributeType.INT).setI(zeros));
        var graph = GraphProto.newBuilder().setName("one_hot")
                .addInput(OnnxValueTypes.port("X", new ValueType.Text(input)))
                .addOutput(OnnxValueTypes.port("Y", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, output))))
                .addNode(encoder);
        return ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(ML).setVersion(1)).build();
    }
}
