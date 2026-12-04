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
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxLegacyTreesTest {
    @TempDir Path directory;

    @Test void aggregatesMultipleVotesAndUsesDefaultMissingRouteAtOpsetOne() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy-aggregation").addInput(port("x", OnnxTensor.FLOAT32, -1, 1));
        var aggregations = List.of("SUM", "AVERAGE", "MIN", "MAX");
        for (var aggregate : aggregations) {
            graph.addNode(regressor(aggregate).addAttribute(text("aggregate_function", aggregate)))
                    .addOutput(port(aggregate, OnnxTensor.FLOAT32, -1, 3));
        }
        graph.addNode(regressor("logistic").addAttribute(text("post_transform", "LOGISTIC")))
                .addOutput(port("logistic", OnnxTensor.FLOAT32, -1, 3));
        // Same target votes in one leaf are applied individually, even for MIN and MAX.
        run(graph, 1, List.of(HostValue.floats(Shape.of(3, 1), -1, 0, Float.NaN)), List.of(
                scores(3, 6.5f, .25f, 0, -.5f, 1, 0, -.5f, 1, 0),
                scores(3, 3.75f, .375f, 0, .25f, .75f, 0, .25f, .75f, 0),
                scores(3, 1.5f, 0, Float.MAX_VALUE, -1, .75f, Float.MAX_VALUE, -1, .75f, Float.MAX_VALUE),
                scores(3, 4, .75f, -Float.MAX_VALUE, 1.5f, .75f, -Float.MAX_VALUE, 1.5f, .75f, -Float.MAX_VALUE),
                scores(3, sigmoid(6.5), sigmoid(.25), .5f, sigmoid(-.5), sigmoid(1), .5f, sigmoid(-.5), sigmoid(1), .5f)));
    }

    @Test void binaryScoreLayoutsAndIntegerLabelsRoundTripAtOpsetTwo() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy-binary").addInput(port("x", OnnxTensor.FLOAT32, -1, 1));
        var explicit = binary("explicit").addAttribute(text("post_transform", "SOFTMAX_ZERO"))
                .addAttribute(floats("base_values", -.125f, .125f))
                .addAttribute(ints("class_treeids", 8, 8, 8, 8, 8)).addAttribute(ints("class_nodeids", 21, 21, 21, 14, 14))
                .addAttribute(ints("class_ids", 1, 0, 0, 0, 1))
                .addAttribute(floats("class_weights", -.125f, -.0625f, -.0625f, .125f, .375f));
        classifierOutput(graph, explicit, "explicit", 2);
        var expected = new ArrayList<>(List.of(
                HostValue.longs(Shape.of(3), 91, -27, 91), scores(2, 1, 0, 0, 1, 1, 0)));
        for (var transform : List.of("NONE", "LOGISTIC", "SOFTMAX", "PROBIT")) {
            boolean probit = transform.equals("PROBIT");
            var compressed = binary(transform).addAttribute(text("post_transform", transform))
                    .addAttribute(floats("base_values", .125f, .25f)).addAttribute(ints("class_treeids", 8, 8))
                    .addAttribute(ints("class_nodeids", 21, 14)).addAttribute(ints("class_ids", 0, 0))
                    .addAttribute(floats("class_weights", .25f, probit ? .875f : .625f));
            classifierOutput(graph, compressed, transform, 2);
            long trueLabel = transform.equals("NONE") || probit ? 91 : -27;
            expected.add(HostValue.longs(Shape.of(3), trueLabel, probit ? 91 : -27, trueLabel));
            expected.add(switch (transform) {
                case "NONE" -> scores(2, .625f, .375f, .25f, .75f, .625f, .375f);
                case "LOGISTIC" -> scores(2, sigmoid(-.375), sigmoid(.375), sigmoid(-.75), sigmoid(.75),
                        sigmoid(-.375), sigmoid(.375));
                case "SOFTMAX" -> scores(2, sigmoid(-.75), sigmoid(.75), sigmoid(-1.5), sigmoid(1.5),
                        sigmoid(-.75), sigmoid(.75));
                case "PROBIT" -> scores(2, .31865027f, -.31865027f, 0, 0, .31865027f, -.31865027f);
                default -> throw new AssertionError(transform);
            });
        }
        run(graph, 2, List.of(HostValue.floats(Shape.of(3, 1), 1, -1, Float.NaN)), expected);
    }

    @Test void unaryIntegerTreesReturnOneScoreAndTheDeclaredLabel() throws Exception {
        long label = Long.MIN_VALUE + 7;
        var graph = GraphProto.newBuilder().setName("legacy-unary").addInput(port("x", OnnxTensor.FLOAT32, -1, 1));
        for (var transform : List.of("NONE", "LOGISTIC")) {
            var tree = nodes("TreeEnsembleClassifier", transform, "BRANCH_GTE", 45, 21, 14)
                    .addAttribute(ints("classlabels_int64s", transform.equals("NONE") ? label : 1))
                    .addAttribute(floats("nodes_values", 0, 0, 0))
                    .addAttribute(floats("base_values", .125f)).addAttribute(text("post_transform", transform))
                    .addAttribute(ints("class_treeids", 8, 8, 8)).addAttribute(ints("class_nodeids", 21, 21, 14))
                    .addAttribute(ints("class_ids", 0, 0, 0)).addAttribute(floats("class_weights", .5f, .375f, -.625f));
            classifierOutput(graph, tree, transform, 1);
        }
        for (int opset : new int[]{1, 3, 4}) {
            run(graph, opset, List.of(HostValue.floats(Shape.of(3, 1), -1, 0, 1)),
                    List.of(HostValue.longs(Shape.of(3), label, label, label), scores(1, -.5f, 1, 1),
                            HostValue.longs(Shape.of(3), 1, 1, 1), scores(1, sigmoid(-.5), sigmoid(1), sigmoid(1))));
        }
    }

    @Test void unaryTreeScoresRetainDoublePrecisionUntilTheFloatOutput() throws Exception {
        var tree = nodes("TreeEnsembleClassifier", "score", "BRANCH_LT", 0, 1, 2)
                .addAttribute(ints("classlabels_int64s", -9))
                .addAttribute(doubles("nodes_values_as_tensor", 1.00000002, 0, 0))
                .addAttribute(doubles("base_values_as_tensor", .125))
                .addAttribute(ints("class_treeids", 8, 8, 8)).addAttribute(ints("class_nodeids", 1, 1, 2))
                .addAttribute(ints("class_ids", 0, 0, 0))
                .addAttribute(doubles("class_weights_as_tensor", 16_777_217, -16_777_216, -.625));
        var graph = GraphProto.newBuilder().setName("legacy-unary-double").addInput(port("x", OnnxTensor.FLOAT64, -1, 1));
        classifierOutput(graph, tree, "score", 1);
        run(graph, 3, List.of(HostValue.doubles(Shape.of(3, 1), 1.00000001, 1.00000002, 1.00000003)),
                List.of(HostValue.longs(Shape.of(3), -9, -9, -9), scores(1, 1.125f, -.5f, -.5f)));
    }

    @Test void tensorThresholdsAndVotesRetainDoublePrecisionAtOpsetThree() throws Exception {
        var raw = ByteBuffer.allocate(3 * Double.BYTES).order(ByteOrder.LITTLE_ENDIAN)
                .putDouble(1.00000002).putDouble(0).putDouble(0).array();
        var doubles = nodes("TreeEnsembleRegressor", "double", "BRANCH_LT", 0, 1, 2)
                .addAttribute(integer("n_targets", 1))
                .addAttribute(tensor("nodes_values_as_tensor", TensorProto.newBuilder().setDataType(OnnxTensor.FLOAT64.number)
                        .addDims(3).setRawData(ByteString.copyFrom(raw))))
                .addAttribute(doubles("nodes_hitrates_as_tensor", 1, .5, .5))
                .addAttribute(doubles("base_values_as_tensor", .125)).addAttribute(ints("target_treeids", 8, 8, 8, 8))
                .addAttribute(ints("target_nodeids", 1, 1, 2, 2)).addAttribute(ints("target_ids", 0, 0, 0, 0))
                .addAttribute(doubles("target_weights_as_tensor", 16_777_217, -16_777_216, -16_777_217, 16_777_216));
        var integers = nodes("TreeEnsembleRegressor", "integers", "BRANCH_EQ", 0, 1, 2).setInput(0, "xi")
                .addAttribute(floats("nodes_values", 16_777_216, 0, 0)).addAttribute(integer("n_targets", 1))
                .addAttribute(ints("target_treeids", 8, 8)).addAttribute(ints("target_nodeids", 1, 2))
                .addAttribute(ints("target_ids", 0, 0)).addAttribute(floats("target_weights", .25f, .75f));
        var constant = operator("TreeEnsembleRegressor", "constant")
                .addAttribute(strings("nodes_modes", "LEAF")).addAttribute(ints("nodes_treeids", 8))
                .addAttribute(ints("nodes_nodeids", 0)).addAttribute(integer("n_targets", 1))
                .addAttribute(ints("target_treeids", 8)).addAttribute(ints("target_nodeids", 0))
                .addAttribute(ints("target_ids", 0)).addAttribute(floats("target_weights", .5f));
        var graph = GraphProto.newBuilder().setName("legacy-regressor-tensors")
                .addInput(port("x", OnnxTensor.FLOAT64, -1, 1)).addInput(port("xi", OnnxTensor.INT32, -1, 1))
                .addNode(doubles).addOutput(port("double", OnnxTensor.FLOAT32, -1, 1))
                .addNode(integers).addOutput(port("integers", OnnxTensor.FLOAT32, -1, 1))
                .addNode(constant).addOutput(port("constant", OnnxTensor.FLOAT32, -1, 1));
        run(graph, 3, List.of(HostValue.doubles(Shape.of(3, 1), 1.00000001, 1.00000003, 1.00000002),
                        HostValue.ints(Shape.of(3, 1), 16_777_216, 16_777_217, 16_777_216)),
                List.of(scores(1, 1.125f, -.875f, -.875f), scores(1, .25f, .75f, .25f), scores(1, .5f, .5f, .5f)));
    }

    @Test void supportsMulticlassTensorTablesAndFirstWinningLabelAtOpsetFour() throws Exception {
        var graph = GraphProto.newBuilder().setName("legacy-multiclass").addInput(port("x", OnnxTensor.INT64, -1, 1));
        for (var transform : List.of("NONE", "SOFTMAX")) {
            var node = nodes("TreeEnsembleClassifier", transform, "BRANCH_LEQ", 67, 9, 42)
                    .addAttribute(ints("classlabels_int64s", Long.MIN_VALUE + 5, 13, Long.MAX_VALUE - 2))
                    .addAttribute(text("post_transform", transform)).addAttribute(doubles("nodes_values_as_tensor", 2, 0, 0))
                    .addAttribute(doubles("base_values_as_tensor", .125, .125, .125))
                    .addAttribute(ints("class_treeids", 8, 8, 8, 8, 8)).addAttribute(ints("class_nodeids", 9, 9, 9, 42, 42))
                    .addAttribute(ints("class_ids", 0, 1, 1, 2, 2))
                    .addAttribute(doubles("class_weights_as_tensor", .375, .5, -.125, .25, .375));
            classifierOutput(graph, node, transform, 3);
        }
        var labels = HostValue.longs(Shape.of(2), Long.MIN_VALUE + 5, Long.MAX_VALUE - 2);
        float hi = (float) (1 / (2 + Math.exp(-.375)));
        float lo = (float) (1 / (1 + 2 * Math.exp(.375)));
        float tail = (float) (1 / (2 + Math.exp(.625)));
        float top = (float) (1 / (1 + 2 * Math.exp(-.625)));
        run(graph, 4, List.of(HostValue.longs(Shape.of(2, 1), 2, 3)),
                List.of(labels, scores(3, .5f, .5f, .125f, .125f, .125f, .75f), labels,
                        scores(3, hi, hi, lo, tail, tail, top)));
    }

    @Test void rejectsDeprecatedOrUnsupportedSchemasAndInvalidTables() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        var regressor = regressor("validation");
        reject("opset", regressor, input, 0);
        reject("deprecated", regressor, input, 5);
        reject("rank-two", regressor, Tensor.input(DataType.FLOAT32, Shape.of(2)), 3);
        reject("INT64 input", regressor, Tensor.input(DataType.FLOAT16, Shape.of(2, 1)), 3);
        reject("Unsupported", regressor.clone().addAttribute(doubles("nodes_hitrates_as_tensor", 1, .5, .5, 1)), input, 2);
        reject("only one", regressor.clone().addAttribute(doubles("nodes_values_as_tensor", 0, 0, 0, 0)), input, 3);
        reject("rank-one", regressor.clone().addAttribute(tensor("nodes_hitrates_as_tensor", TensorProto.newBuilder()
                .setDataType(OnnxTensor.FLOAT64.number).addDims(2).addDims(2))), input, 3);
        reject("nodes_modes length", replace(regressor, strings("nodes_modes", "LEAF")), input, 3);
        reject("cycle", replace(regressor, ints("nodes_truenodeids", 0, 0, 0, 0)), input, 3);
        reject("unreachable", replace(regressor, ints("nodes_truenodeids", 0, 2, 0, 0)), input, 3);
        reject("unknown node", replace(regressor, ints("nodes_falsenodeids", 0, 87, 0, 0)), input, 3);
        reject("votes must refer to leaves", replace(regressor, ints("target_nodeids", 0, 1, 1, 2, 2, 0, 0)), input, 3);
        reject("score width", replace(regressor, ints("target_ids", 0, 0, 3, 0, 1, 0, 1)), input, 3);
        reject("aggregate_function", regressor.clone().addAttribute(text("aggregate_function", "MEAN")), input, 3);
        reject("post_transform", regressor.clone().addAttribute(text("post_transform", "RELU")), input, 3);
        var binary = binary("validation").addAttribute(ints("class_treeids", 8, 8))
                .addAttribute(ints("class_nodeids", 21, 14)).addAttribute(ints("class_ids", 0, 0))
                .addAttribute(floats("class_weights", .25f, .75f));
        reject("both integer and string labels", binary.clone().addAttribute(strings("classlabels_strings", "a", "b")), input, 3);
        reject("at least one", replace(binary, ints("classlabels_int64s")), input, 3);
        reject("compressed binary", replace(binary, ints("class_ids", 1, 1)), input, 3);
    }

    private static NodeProto.Builder regressor(String output) {
        // Tree 9 is stored first but evaluated after tree 3; tree-local node ids are independent.
        return operator("TreeEnsembleRegressor", output).addAttribute(integer("n_targets", 3))
                .addAttribute(ints("nodes_treeids", 9, 3, 3, 3)).addAttribute(ints("nodes_nodeids", 0, 0, 1, 2))
                .addAttribute(ints("nodes_featureids", 0, 0, 0, 0)).addAttribute(floats("nodes_values", 0, 0, 0, 0))
                .addAttribute(strings("nodes_modes", "LEAF", "BRANCH_NEQ", "LEAF", "LEAF"))
                .addAttribute(ints("nodes_truenodeids", 0, 1, 0, 0)).addAttribute(ints("nodes_falsenodeids", 0, 2, 0, 0))
                .addAttribute(ints("target_treeids", 3, 3, 3, 3, 3, 9, 9)).addAttribute(ints("target_nodeids", 1, 1, 1, 2, 2, 0, 0))
                .addAttribute(ints("target_ids", 0, 0, 1, 0, 1, 0, 1))
                .addAttribute(floats("target_weights", 2, 3, -.5f, -2, .25f, .5f, .25f))
                .addAttribute(floats("base_values", 1, .5f, 0));
    }

    private static NodeProto.Builder binary(String output) {
        return nodes("TreeEnsembleClassifier", output, "BRANCH_GTE", 45, 21, 14)
                .addAttribute(ints("classlabels_int64s", 91, -27)).addAttribute(floats("nodes_values", 0, 0, 0))
                .addAttribute(ints("nodes_missing_value_tracks_true", 1, 0, 0));
    }

    private static NodeProto.Builder nodes(String op, String output, String mode, long root, long yes, long no) {
        return operator(op, output).addAttribute(strings("nodes_modes", mode, "LEAF", "LEAF"))
                .addAttribute(ints("nodes_treeids", 8, 8, 8)).addAttribute(ints("nodes_nodeids", root, yes, no))
                .addAttribute(ints("nodes_featureids", 0, 0, 0)).addAttribute(ints("nodes_truenodeids", yes, 0, 0))
                .addAttribute(ints("nodes_falsenodeids", no, 0, 0));
    }

    private static NodeProto.Builder operator(String op, String output) {
        var node = NodeProto.newBuilder().setDomain("ai.onnx.ml").setOpType(op).addInput("x");
        if (op.equals("TreeEnsembleClassifier")) node.addOutput(output + "labels");
        return node.addOutput(output);
    }

    private static void classifierOutput(GraphProto.Builder graph, NodeProto.Builder node, String name, int width) {
        graph.addNode(node).addOutput(port(name + "labels", OnnxTensor.INT64, -1)).addOutput(port(name, OnnxTensor.FLOAT32, -1, width));
    }

    private void run(GraphProto.Builder graph, int mlOpset, List<HostValue> inputs, List<HostValue> expected) throws Exception {
        var original = Files.write(directory.resolve("legacy.onnx"), ModelProto.newBuilder().setGraph(graph).setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(mlOpset)).build().toByteArray());
        var imported = Onnx.read(original);
        var detached = directory.resolve("detached.onnx");
        Onnx.write(detached, imported);
        Files.delete(original);
        var standard = ModelProto.parseFrom(Files.readAllBytes(detached));
        assertTrue(standard.getGraph().getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        var reimported = Onnx.read(detached);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(imported, reimported)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        var actual = session.run(inputs);
                        assertEquals(expected.size(), actual.size(), provider);
                        for (int i = 0; i < expected.size(); i++) {
                            var value = expected.get(i);
                            var descriptor = actual.get(i).descriptor();
                            assertEquals(value.descriptor().shape(), descriptor.shape(), provider + " output " + i);
                            assertEquals(value.descriptor().dataType(), descriptor.dataType(), provider + " output " + i);
                            if (descriptor.dataType() == DataType.FLOAT32) {
                                assertArrayEquals(value.toFloatArray(), actual.get(i).toFloatArray(), 1e-5f, provider + " output " + i);
                            } else {
                                assertArrayEquals(value.toByteArray(), actual.get(i).toByteArray(), provider + " output " + i);
                            }
                        }
                    }
                }
            }
        }
    }

    private static HostValue scores(int width, float... values) {
        return HostValue.floats(Shape.of(values.length / width, width), values);
    }

    private static float sigmoid(double value) { return (float) (1 / (1 + Math.exp(-value))); }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long extent : dimensions) {
            if (extent < 0) shape.addDimBuilder().setDimParam("batch");
            else shape.addDimBuilder().setDimValue(extent);
        }
        return port;
    }

    private static AttributeProto.Builder attr(String name, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }

    private static AttributeProto text(String name, String value) {
        return attr(name, AttributeType.STRING).setS(ByteString.copyFromUtf8(value)).build();
    }

    private static AttributeProto integer(String name, long value) { return attr(name, AttributeType.INT).setI(value).build(); }

    private static AttributeProto ints(String name, long... values) {
        var attribute = attr(name, AttributeType.INTS);
        for (long value : values) attribute.addInts(value);
        return attribute.build();
    }

    private static AttributeProto strings(String name, String... values) {
        var attribute = attr(name, AttributeType.STRINGS);
        for (var value : values) attribute.addStrings(ByteString.copyFromUtf8(value));
        return attribute.build();
    }

    private static AttributeProto floats(String name, float... values) {
        var attribute = attr(name, AttributeType.FLOATS);
        for (float value : values) attribute.addFloats(value);
        return attribute.build();
    }

    private static AttributeProto doubles(String name, double... values) {
        var data = TensorProto.newBuilder().setDataType(OnnxTensor.FLOAT64.number).addDims(values.length);
        for (double value : values) data.addDoubleData(value);
        return tensor(name, data);
    }

    private static AttributeProto tensor(String name, TensorProto.Builder data) {
        return attr(name, AttributeType.TENSOR).setT(data).build();
    }

    private static NodeProto.Builder replace(NodeProto.Builder node, AttributeProto attr) {
        for (int i = 0; i < node.getAttributeCount(); i++) {
            if (node.getAttribute(i).getName().equals(attr.getName())) return node.clone().setAttribute(i, attr);
        }
        throw new AssertionError(attr.getName());
    }

    private static void reject(String message, NodeProto.Builder node, Tensor input, long opset) {
        var problem = assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(node.build(), List.of(input), opset, null));
        assertTrue(problem.getMessage().contains(message), problem::getMessage);
    }
}
