package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxMlTest {
    @TempDir Path directory;

    @Test void importsAndExportsMixedNativeLoweringsWithDynamicBatches() throws Exception {
        var graph = GraphProto.newBuilder().setName("ml-transforms")
                .addInput(port("data", OnnxTensor.FLOAT64, -1, 2))
                .addInput(port("integers", OnnxTensor.INT64, 3))
                .addInput(port("indices", OnnxTensor.INT64, 1, 2))
                .addInput(port("features", OnnxTensor.INT64, 3))
                .addNode(ml("Imputer", "imputed", "data").addAttribute(floats("imputed_value_floats", 3, 4))
                        .addAttribute(real("replaced_value_float", Float.NaN)))
                .addNode(ml("Normalizer", "normalized", "imputed").addAttribute(text("norm", "L2")))
                .addNode(ml("Scaler", "scaled", "imputed").addAttribute(floats("offset", 1, 2))
                        .addAttribute(floats("scale", 2, 3)))
                .addNode(ml("LinearRegressor", "scores", "scaled").addAttribute(integer("targets", 2))
                        .addAttribute(floats("coefficients", 1, 2, -1, 0.5f)).addAttribute(floats("intercepts", 1, -1)))
                .addNode(NodeProto.newBuilder().setOpType("Add").addInput("scores").addInput("normalized").addOutput("mixed"))
                .addNode(ml("Binarizer", "binary", "integers").addAttribute(real("threshold", 0x1p54f)))
                .addNode(ml("ArrayFeatureExtractor", "selected", "features", "indices"))
                .addNode(ml("FeatureVectorizer", "vectorized", "selected", "features")
                        .addAttribute(attribute("inputdimensions", AttributeType.INTS).addInts(3).addInts(2)))
                .addOutput(port("mixed", OnnxTensor.FLOAT32, -1, 2))
                .addOutput(port("imputed", OnnxTensor.FLOAT64, -1, 2))
                .addOutput(port("binary", OnnxTensor.INT64, 3))
                .addOutput(port("selected", OnnxTensor.INT64, 1, 2))
                .addOutput(port("vectorized", OnnxTensor.FLOAT32, 1, 5))
                .addOutput(port("scaled", OnnxTensor.FLOAT32, -1, 2));
        Path source = directory.resolve("ml.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(5)).build().toByteArray());
        var lowered = Onnx.read(source);
        Path exported = directory.resolve("standard.onnx");
        Onnx.write(exported, lowered);
        assertTrue(ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph().getNodeList().stream()
                .allMatch(node -> node.getDomain().isEmpty()));
        var reimported = Onnx.read(exported);
        long boundary = 1L << 54;
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(lowered, reimported)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        var results = session.run(List.of(HostValue.doubles(Shape.of(2, 2), Float.NaN, -4, 0, 0),
                                HostValue.longs(Shape.of(3), boundary - 1, boundary, boundary + 1),
                                HostValue.longs(Shape.of(1, 2), 2, 0), HostValue.longs(Shape.of(3), 7, 8, 9)));
                        assertEquals(Shape.of(2, 2), results.get(0).descriptor().shape());
                        assertArrayEquals(new float[]{-30.4f, -14.8f, -13, -2}, results.get(0).toFloatArray(), 1e-5f);
                        assertArrayEquals(new double[]{3, -4, 0, 0}, results.get(1).toDoubleArray());
                        assertArrayEquals(new long[]{0, 0, 1}, results.get(2).toLongArray());
                        assertEquals(Shape.of(1, 2), results.get(3).descriptor().shape());
                        assertArrayEquals(new long[]{9, 7}, results.get(3).toLongArray());
                        assertArrayEquals(new float[]{9, 7, 0, 7, 8}, results.get(4).toFloatArray());
                        var scaled = results.get(5);
                        assertEquals(DataType.FLOAT32, scaled.descriptor().dataType());
                        assertArrayEquals(new float[]{4, -18, -2, -6}, scaled.toFloatArray());
                    }
                }
            }
        }
    }

    @Test void checksSchemaVersionsAttributePayloadsAndFeatureWidths() {
        var vector = Tensor.input(new TensorDescriptor(DataType.INT32, Shape.of(2)));
        assertEquals(vector.descriptor(), OnnxMl.read(ml("Binarizer", "y", "x").build(), List.of(vector), 1, null)
                .getFirst().descriptor());
        assertThrows(IllegalArgumentException.class,
                () -> OnnxMl.read(ml("Binarizer", "y", "x").build(), List.of(vector), 6, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(ml("Binarizer", "y", "x")
                .addAttribute(real("unexpected", 0)).build(), List.of(vector), 1, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(ml("Binarizer", "y", "x")
                .addAttribute(integer("threshold", 0)).build(), List.of(vector), 1, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(ml("Scaler", "y", "x")
                .addAttribute(floats("scale", 1, 2, 3)).build(), List.of(vector), 1, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(ml("Imputer", "y", "x")
                .addAttribute(attribute("imputed_value_int64s", AttributeType.INTS).addInts(Long.MAX_VALUE))
                .build(), List.of(vector), 1, null));
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number).getShapeBuilder();
        for (long extent : dimensions) {
            var dim = shape.addDimBuilder();
            if (extent < 0) dim.setDimParam("batch");
            else dim.setDimValue(extent);
        }
        return info;
    }

    private static NodeProto.Builder ml(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setDomain("ai.onnx.ml").setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder attribute(String name, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }

    private static AttributeProto.Builder floats(String name, float... values) {
        var result = attribute(name, AttributeType.FLOATS);
        for (float value : values) result.addFloats(value);
        return result;
    }

    private static AttributeProto.Builder real(String name, float value) {
        return attribute(name, AttributeType.FLOAT).setF(value);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return attribute(name, AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder text(String name, String value) {
        return attribute(name, AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }
}
