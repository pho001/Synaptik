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
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxMlClassificationTest {
    @TempDir Path directory;

    @Test void historicalLabelEncoderUsesFloatBits() throws Exception {
        // The first mapping mirrors ONNX 1.23.2's test_label_encoder_float_int, at historical schema versions.
        float nanKey = Float.intBitsToFloat(0x7fc0_0001);
        float otherNaN = Float.intBitsToFloat(0x7fc0_0002);
        long key = (1L << 54) + 1;
        var graph = GraphProto.newBuilder().setName("historical-encoder")
                .addInput(port("x", OnnxTensor.FLOAT32, 5, 1))
                .addInput(port("bits", OnnxTensor.FLOAT32, 4))
                .addInput(port("scalar", OnnxTensor.INT64))
                .addNode(ml("LabelEncoder", "x", "encoded").addAttribute(floats("keys_floats", 4, 1, 2, 3))
                        .addAttribute(ints("values_int64s", 0, 1, 2, 3)).addAttribute(integer("default_int64", -5)))
                .addNode(ml("LabelEncoder", "bits", "encoded_bits").addAttribute(floats("keys_floats", 0.0f, -0.0f, nanKey))
                        .addAttribute(ints("values_int64s", 17, 18, 19)))
                .addNode(ml("LabelEncoder", "scalar", "hit").addAttribute(ints("keys_int64s", key))
                        .addAttribute(floats("values_floats", 2.5f)))
                .addNode(ml("LabelEncoder", "scalar", "miss").addAttribute(ints("keys_int64s", key - 1))
                        .addAttribute(floats("values_floats", 3.5f)))
                .addOutput(port("encoded", OnnxTensor.INT64, 5, 1))
                .addOutput(port("encoded_bits", OnnxTensor.INT64, 4))
                .addOutput(port("hit", OnnxTensor.FLOAT32))
                .addOutput(port("miss", OnnxTensor.FLOAT32));
        var inputs = List.of(HostValue.floats(Shape.of(5, 1), 0, 1, Float.NaN, 3, 4),
                HostValue.floats(Shape.of(4), 0.0f, -0.0f, nanKey, otherNaN), HostValue.longs(Shape.scalar(), key));
        for (int version : new int[]{2, 3}) {
            runRoundTrip(graph, version, inputs, results -> {
                assertArrayEquals(new long[]{-5, 1, -5, 3, 0}, results.get(0).toLongArray());
                assertArrayEquals(new long[]{17, 18, 19, -1}, results.get(1).toLongArray());
                assertEquals(Shape.scalar(), results.get(2).descriptor().shape());
                assertArrayEquals(new float[]{2.5f}, results.get(2).toFloatArray());
                assertEquals(Integer.MIN_VALUE, Float.floatToRawIntBits(results.get(3).toFloatArray()[0]));
            });
        }
    }

    @Test void roundTripsTensorMappingClassifierAndOneHotOnBothCpus() throws Exception {
        long first = (1L << 54) + 1;
        double otherNaN = Double.longBitsToDouble(0x7ff8_0000_0000_0001L);
        var rawKeys = ByteBuffer.allocate(6 * Double.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (double key : new double[]{0.0, 2, Double.NaN, -1.5, -0.0, otherNaN}) rawKeys.putDouble(key);
        var keys = tensor(OnnxTensor.FLOAT64, 6).setRawData(ByteString.copyFrom(rawKeys.array()));
        var values = tensor(OnnxTensor.INT16, 6).addAllInt32Data(List.of(11, -2, 3, -6, 0, 4));
        var fallback = tensor(OnnxTensor.INT16, 1).addInt32Data(-3);
        var graph = GraphProto.newBuilder().setName("mixed-ml-classification")
                .addInput(port("x", OnnxTensor.FLOAT64, -1, 2))
                .addNode(ml("LabelEncoder", "x", "mapped").addAttribute(tensorAttribute("keys_tensor", keys))
                        .addAttribute(tensorAttribute("values_tensor", values)).addAttribute(tensorAttribute("default_tensor", fallback)))
                .addNode(NodeProto.newBuilder().setOpType("Cast").addInput("mapped").addOutput("features")
                        .addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(ml("LinearClassifier", "features", "labels", "scores")
                        .addAttribute(ints("classlabels_ints", first, -7)).addAttribute(floats("coefficients", 1, -1))
                        .addAttribute(floats("intercepts", 0)))
                .addNode(ml("OneHotEncoder", "labels", "hot").addAttribute(ints("cats_int64s", first, -7)))
                .addNode(NodeProto.newBuilder().setOpType("Add").addInput("hot").addInput("scores").addOutput("mixed"))
                .addOutput(port("mapped", OnnxTensor.INT16, -1, 2))
                .addOutput(port("labels", OnnxTensor.INT64, -1))
                .addOutput(port("mixed", OnnxTensor.FLOAT32, -1, 2));
        runRoundTrip(graph, 4, List.of(HostValue.doubles(Shape.of(4, 2), 0.0, -0.0, 2, -1.5,
                otherNaN, 2, 17, 17)), results -> {
            assertEquals(OnnxTensor.INT16.descriptor(Shape.of(4, 2)), results.get(0).descriptor());
            assertArrayEquals(new int[]{0, 0, -2, -6, 4, -2, -3, -3}, results.get(0).toIntArray());
            assertArrayEquals(new long[]{first, -7, -7, first}, results.get(1).toLongArray());
            assertArrayEquals(new float[]{1, 0, -4, 5, -6, 7, 1, 0}, results.get(2).toFloatArray(), 1e-6f);
        });
    }

    @Test void classifierMatchesPinnedMulticlassReferenceTransforms() throws Exception {
        // ONNX 1.23.2 tests/python/reference_evaluator_ml_test.py::test_linear_classifier_multi.
        String[] transforms = {"NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"};
        float[] softmax = {0.852656f, 0.009192f, 0.138152f, 0.318722f, 0.05216f, 0.629118f,
                0.036323f, 0.090237f, 0.87344f};
        float[][] expected = {
                {2.41f, -2.12f, 0.59f, 0.67f, -1.14f, 1.35f, -1.07f, -0.16f, 2.11f},
                {0.917587f, 0.107168f, 0.643365f, 0.661503f, 0.24232f, 0.79413f, 0.255403f, 0.460085f, 0.891871f},
                softmax, softmax,
                {-0.527324f, -0.445471f, -1.080504f, -0.067731f, 0.316014f, -0.310748f, 0.377252f, 1.405167f, 0.295001f}
        };
        var graph = GraphProto.newBuilder().setName("classifier-reference").addInput(port("x", OnnxTensor.FLOAT32, -1, 2));
        for (String transform : transforms) {
            boolean probit = transform.equals("PROBIT");
            var coeff = probit ? new float[]{0.058f, 0.029f, 0.09f, 0.058f, 0.029f, 0.09f}
                    : new float[]{-0.58f, -0.29f, -0.09f, 0.58f, 0.29f, 0.09f};
            var intercepts = probit ? new float[]{0.27f, 0.27f, 0.05f} : new float[]{2.7f, -2.7f, 0.5f};
            graph.addNode(ml("LinearClassifier", "x", "labels" + transform, "scores" + transform)
                            .addAttribute(ints("classlabels_ints", 0, 1, 2)).addAttribute(floats("coefficients", coeff))
                            .addAttribute(floats("intercepts", intercepts)).addAttribute(text("post_transform", transform)))
                    .addOutput(port("labels" + transform, OnnxTensor.INT64, -1))
                    .addOutput(port("scores" + transform, OnnxTensor.FLOAT32, -1, 3));
        }
        runRoundTrip(graph, 1, List.of(HostValue.floats(Shape.of(3, 2), 0, 1, 2, 3, 4, 5)), results -> {
            for (int i = 0; i < transforms.length; i++) {
                assertArrayEquals(i == 4 ? new long[]{1, 1, 1} : new long[]{0, 2, 2}, results.get(2 * i).toLongArray());
                assertArrayEquals(expected[i], results.get(2 * i + 1).toFloatArray(), 1e-4f, transforms[i]);
            }
        });
    }

    @Test void supportsVectorAndUnaryClassifiersAndChecksUnknownCategories() throws Exception {
        var graph = GraphProto.newBuilder().setName("optional-ml-attributes")
                .addInput(port("x", OnnxTensor.INT32, 2))
                .addInput(port("categories", OnnxTensor.FLOAT64, 2))
                .addNode(ml("LinearClassifier", "x", "binary", "binary_scores")
                        .addAttribute(ints("classlabels_ints", 3, 8)).addAttribute(floats("coefficients", 1, 2, 0, 1)))
                .addNode(ml("LinearClassifier", "x", "unary", "unary_scores")
                        .addAttribute(ints("classlabels_ints", 8)).addAttribute(floats("coefficients", 1, 2)))
                .addNode(ml("OneHotEncoder", "categories", "encoded").addAttribute(ints("cats_int64s", -1, 2))
                        .addAttribute(integer("zeros", 0)))
                .addOutput(port("binary", OnnxTensor.INT64, 1))
                .addOutput(port("binary_scores", OnnxTensor.FLOAT32, 1, 2))
                .addOutput(port("unary", OnnxTensor.INT64, 1))
                .addOutput(port("unary_scores", OnnxTensor.FLOAT32, 1, 1))
                .addOutput(port("encoded", OnnxTensor.FLOAT32, 2, 2));
        var x = HostValue.ints(Shape.of(2), 1, -2);
        runRoundTrip(graph, 5, List.of(x, HostValue.doubles(Shape.of(2), -1.75, 2.5)), results -> {
            assertArrayEquals(new long[]{8}, results.get(0).toLongArray());
            assertArrayEquals(new float[]{-3, -2}, results.get(1).toFloatArray());
            assertArrayEquals(new long[]{0}, results.get(2).toLongArray());
            assertArrayEquals(new float[]{-3}, results.get(3).toFloatArray());
            assertArrayEquals(new float[]{1, 0, 0, 1}, results.get(4).toFloatArray());
        }, List.of(x, HostValue.doubles(Shape.of(2), 0, 2)));
    }

    @Test void unaryLinearClassifierRetainsThresholdAndOutputShapeAfterTransform() throws Exception {
        long label = Long.MIN_VALUE + 4;
        var graph = GraphProto.newBuilder().setName("linear-unary").addInput(port("x", OnnxTensor.FLOAT32, 3, 1));
        for (var transform : List.of("NONE", "LOGISTIC", "SOFTMAX")) {
            graph.addNode(ml("LinearClassifier", "x", "labels" + transform, "scores" + transform)
                            .addAttribute(ints("classlabels_ints", label)).addAttribute(floats("coefficients", 1))
                            .addAttribute(floats("intercepts", 0)).addAttribute(text("post_transform", transform)))
                    .addOutput(port("labels" + transform, OnnxTensor.INT64, 3))
                    .addOutput(port("scores" + transform, OnnxTensor.FLOAT32, 3, 1));
        }
        runRoundTrip(graph, 1, List.of(HostValue.floats(Shape.of(3, 1), -1, 0, 1)), results -> {
            assertArrayEquals(new long[]{0, label, label}, results.get(0).toLongArray());
            assertArrayEquals(new float[]{-1, 0, 1}, results.get(1).toFloatArray());
            assertArrayEquals(new long[]{0, label, label}, results.get(2).toLongArray());
            assertArrayEquals(new float[]{.26894142f, .5f, .73105858f}, results.get(3).toFloatArray(), 1e-6f);
            assertArrayEquals(new long[]{label, label, label}, results.get(4).toLongArray());
            assertArrayEquals(new float[]{1, 1, 1}, results.get(5).toFloatArray());
            for (int i = 1; i < results.size(); i += 2) assertEquals(Shape.of(3, 1), results.get(i).descriptor().shape());
        });
    }

    @Test void rejectsNonNumericHistoryAndInvalidTensorAttributes() {
        var input = Tensor.input(new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var valid = ml("LabelEncoder", "x", "y").addAttribute(ints("keys_int64s", 8)).addAttribute(ints("values_int64s", 9));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(valid.build(), List.of(input), 1, null));
        var tensor = tensor(OnnxTensor.INT64, 1).addInt64Data(4);
        var tensors = ml("LabelEncoder", "x", "y").addAttribute(tensorAttribute("keys_tensor", tensor))
                .addAttribute(tensorAttribute("values_tensor", tensor));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(tensors.build(), List.of(input), 3, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(tensors.clone().addAttribute(ints("keys_int64s", 4))
                .build(), List.of(input), 4, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(tensors.clone().addAttribute(tensorAttribute("default_tensor",
                tensor(OnnxTensor.INT64, 2).addAllInt64Data(List.of(0L, 1L)))).build(), List.of(input), 4, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(valid.clone().addAttribute(text("default_string", "unknown"))
                .build(), List.of(input), 5, null));
    }

    private void runRoundTrip(GraphProto.Builder graph, int mlVersion, List<HostValue> inputs,
                              Consumer<List<HostValue>> verify) throws Exception {
        runRoundTrip(graph, mlVersion, inputs, verify, null);
    }

    private void runRoundTrip(GraphProto.Builder graph, int mlVersion, List<HostValue> inputs,
                              Consumer<List<HostValue>> verify, List<HostValue> invalid) throws Exception {
        Path source = directory.resolve(graph.getName() + mlVersion + ".onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(mlVersion))
                .build().toByteArray());
        var lowered = Onnx.read(source);
        Path exported = directory.resolve(graph.getName() + mlVersion + "-standard.onnx");
        Onnx.write(exported, lowered);
        var standard = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(standard.getGraph().getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        var reimported = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(lowered, reimported)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        verify.accept(session.run(inputs));
                        if (invalid != null) {
                            var failure = assertThrows(IllegalArgumentException.class, () -> session.run(invalid), provider);
                            assertTrue(failure.getMessage().contains("Index is outside its data axis"), failure::getMessage);
                        }
                    }
                }
            }
        }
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

    private static NodeProto.Builder ml(String kind, String input, String... outputs) {
        return NodeProto.newBuilder().setDomain("ai.onnx.ml").setOpType(kind).addInput(input).addAllOutput(List.of(outputs));
    }

    private static AttributeProto.Builder attribute(String name, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }

    private static AttributeProto.Builder floats(String name, float... values) {
        var result = attribute(name, AttributeType.FLOATS);
        for (float value : values) result.addFloats(value);
        return result;
    }

    private static AttributeProto.Builder ints(String name, long... values) {
        var result = attribute(name, AttributeType.INTS);
        for (long value : values) result.addInts(value);
        return result;
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return attribute(name, AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder text(String name, String value) {
        return attribute(name, AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }

    private static TensorProto.Builder tensor(OnnxTensor dtype, long size) {
        return TensorProto.newBuilder().setDataType(dtype.number).addDims(size);
    }

    private static AttributeProto.Builder tensorAttribute(String name, TensorProto.Builder tensor) {
        return attribute(name, AttributeType.TENSOR).setT(tensor);
    }
}
