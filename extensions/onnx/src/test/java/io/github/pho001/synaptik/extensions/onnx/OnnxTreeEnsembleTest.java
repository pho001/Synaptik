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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxTreeEnsembleTest {
    @TempDir Path directory;

    @Test void comparisonsAndMembershipSurviveStandardOnnxRoundTrip() throws Exception {
        var numeric = node("comparisons", 7, new byte[]{0, 1, 2, 3, 4, 5, 5}, new float[7])
                .addAttribute(ints("tree_roots", 0, 1, 2, 3, 4, 5, 6))
                .addAttribute(ints("nodes_featureids", 0, 0, 0, 0, 0, 0, 0))
                .addAttribute(ints("nodes_truenodeids", 0, 2, 4, 6, 8, 10, 12))
                .addAttribute(ints("nodes_falsenodeids", 1, 3, 5, 7, 9, 11, 13))
                .addAttribute(ints("nodes_trueleafs", 1, 1, 1, 1, 1, 1, 1))
                .addAttribute(ints("nodes_falseleafs", 1, 1, 1, 1, 1, 1, 1))
                .addAttribute(ints("nodes_missing_value_tracks_true", 1, 0, 0, 0, 0, 0, 1))
                .addAttribute(ints("leaf_targetids", 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6))
                .addAttribute(floats("leaf_weights", 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1));
        var graph = GraphProto.newBuilder().setName("tree-branches")
                .addInput(port("x", 1)).addOutput(port("comparisons", 7)).addOutput(port("membership", 2))
                .addNode(numeric).addNode(membership());
        var model = Onnx.read(source("branches", graph));
        var standard = directory.resolve("standard.onnx");
        Onnx.write(standard, model);
        assertTrue(ModelProto.parseFrom(Files.readAllBytes(standard)).getGraph().getNodeList().stream()
                .allMatch(node -> node.getDomain().isEmpty()));
        var roundTrip = Onnx.read(standard);
        var data = HostValue.floats(Shape.of(7, 1), -2, -1, -0.0f, 1, 2, Float.NaN, Float.POSITIVE_INFINITY);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var candidate : List.of(model, roundTrip)) {
                    try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                        var output = session.run(List.of(data));
                        assertEquals(Shape.of(7, 7), output.get(0).descriptor().shape());
                        assertArrayEquals(new float[]{
                                1, 1, -1, -1, -1, 1, 1,
                                1, 1, -1, -1, -1, 1, 1,
                                1, -1, 1, -1, 1, -1, -1,
                                -1, -1, 1, 1, -1, 1, 1,
                                -1, -1, 1, 1, -1, 1, 1,
                                1, -1, -1, -1, -1, -1, 1,
                                -1, -1, 1, 1, -1, 1, 1}, output.get(0).toFloatArray());
                        assertEquals(Shape.of(7, 2), output.get(1).descriptor().shape());
                        assertArrayEquals(new float[]{40, 0, 0, 30, 0, 30, 10, 0, 0, 20, 10, 0, 10, 0},
                                output.get(1).toFloatArray());
                    }
                }
            }
        }
    }

    @Test void aggregatesSparseTargetsAndAppliesAllScoreTransforms() throws Exception {
        var graph = GraphProto.newBuilder().setName("tree-scores").addInput(port("x", 0));
        for (int i = 0; i < 8; i++) {
            String output = "score" + i;
            graph.addOutput(port(output, 3)).addNode(constantForest(output)
                    .addAttribute(integer("aggregate_function", i < 4 ? i : 1))
                    .addAttribute(integer("post_transform", i < 4 ? 0 : i - 3)));
        }
        var model = Onnx.read(source("scores", graph));
        var sumExponentials = Math.exp(0.75) + Math.exp(0.25) + 1;
        float[][] expected = {
                {0.1875f, 0.0625f, 0}, {0.75f, 0.25f, 0}, {0.25f, -0.5f, Float.MAX_VALUE},
                {0.5f, 0.75f, -Float.MAX_VALUE},
                {(float) (Math.exp(0.75) / sumExponentials), (float) (Math.exp(0.25) / sumExponentials),
                        (float) (1 / sumExponentials)},
                {0.6791787f, 0.5621765f, 0.5f}, {0.6224593f, 0.3775407f, 0}, {0.674574f, -0.674574f, 0}};
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var output = session.run(List.of(HostValue.floats(Shape.of(2, 0))));
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(Shape.of(2, 3), output.get(i).descriptor().shape());
                    var row = expected[i];
                    assertArrayEquals(new float[]{row[0], row[1], row[2], row[0], row[1], row[2]},
                            output.get(i).toFloatArray(), 1e-5f, "score" + i);
                }
            }
        }
    }

    @Test void handlesFloat16ThresholdsWeightsAndDefaultTargetWidth() {
        var example = NodeProto.newBuilder().setOpType("TreeEnsemble").setDomain("ai.onnx.ml").addInput("x").addOutput("y")
                .addAttribute(modes((byte) 2)).addAttribute(halves("nodes_splits", 1))
                .addAttribute(ints("tree_roots", 0)).addAttribute(ints("nodes_featureids", 0))
                .addAttribute(ints("nodes_truenodeids", 0)).addAttribute(ints("nodes_falsenodeids", 1))
                .addAttribute(ints("nodes_trueleafs", 1)).addAttribute(ints("nodes_falseleafs", 1))
                .addAttribute(ints("leaf_targetids", 1, 0)).addAttribute(halves("leaf_weights", 2.5f, -1.5f))
                .addAttribute(floats("nodes_hitrates", 0.75f)).build();
        var input = Tensor.input(DataType.FLOAT16, Shape.of(2, 1));
        var output = OnnxMl.read(example, List.of(input), 5, null).getFirst();
        assertEquals(DataType.FLOAT16, output.descriptor().dataType());
        assertEquals(Shape.of(2, 2), output.descriptor().shape());
        var data = HostValue.fromNestedArray(DataType.FLOAT16, new float[][]{{-8}, {1}});
        var expected = HostValue.fromNestedArray(DataType.FLOAT16, new float[][]{{-1.5f, 0}, {0, 2.5f}});
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(output).inputs(input).compilePolymorphic()) {
                assertArrayEquals(expected.toByteArray(), function.run(List.of(data)).getFirst().toByteArray());
            }
        }
    }

    @Test void rejectsInvalidTablesAttributesAndCycles() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        var valid = membership();
        rejects("opset", valid, input, 4);
        rejects("rank-two", valid, Tensor.input(DataType.FLOAT32, Shape.of(2)), 5);
        rejects("FLOAT16, FLOAT, or DOUBLE", valid, Tensor.input(DataType.INT32, Shape.of(2, 1)), 5);
        rejects("Duplicate", valid.clone().addAttribute(integer("n_targets", 2)), input, 5);
        rejects("Invalid payload", replace(valid, ints("n_targets", 2)), input, 5);
        rejects("aggregate_function", valid.clone().addAttribute(integer("aggregate_function", -1)), input, 5);
        rejects("post_transform", valid.clone().addAttribute(integer("post_transform", 5)), input, 5);
        rejects("dtype", replace(valid, floats("nodes_modes", 6, 6, 0)), input, 5);
        rejects("nodes_modes", replace(valid, modes((byte) 6, (byte) 6, (byte) 7)), input, 5);
        rejects("nodes_modes tensor", replace(valid, tensor("nodes_modes", TensorProto.newBuilder()
                .setDataType(OnnxTensor.UINT8.number).addDims(3).setRawData(ByteString.copyFrom(new byte[]{6})))), input, 5);
        rejects("feature index", replace(valid, ints("nodes_featureids", 0, 1, 0)), input, 5);
        rejects("nodes_missing_value_tracks_true length",
                replace(valid, ints("nodes_missing_value_tracks_true", 1)), input, 5);
        rejects("nodes_falseleafs", replace(valid, ints("nodes_falseleafs", 1, 1, 2)), input, 5);
        rejects("tree_roots", replace(valid, ints("tree_roots", 3)), input, 5);
        rejects("nodes_truenodeids", replace(valid, ints("nodes_truenodeids", 0, 4, 1)), input, 5);
        rejects("leaf_targetids", replace(valid, ints("leaf_targetids", 0, 1, 2, 0)), input, 5);
        rejects("membership_values is required", valid.clone().clearAttribute().addAllAttribute(valid.getAttributeList()
                .stream().filter(attr -> !attr.getName().equals("membership_values")).toList()), input, 5);
        rejects("NaN delimiter", replace(valid, floats("membership_values", 1, Float.NaN, 0)), input, 5);
        rejects("extra entries", replace(valid, floats("membership_values", 1, Float.NaN, 0, Float.NaN, 9)), input, 5);
        rejects("cycle", replace(valid, ints("nodes_truenodeids", 0, 2, 2)), input, 5);
    }

    private static NodeProto.Builder membership() {
        // Membership tables follow node array order, not a root-first traversal; zero is an ordinary member.
        return node("membership", 2, new byte[]{6, 6, 0}, new float[]{Float.NaN, 17, 0})
                .addAttribute(ints("tree_roots", 2)).addAttribute(ints("nodes_featureids", 0, 0, 0))
                .addAttribute(ints("nodes_truenodeids", 0, 2, 1)).addAttribute(ints("nodes_falsenodeids", 1, 3, 0))
                .addAttribute(ints("nodes_trueleafs", 1, 1, 0)).addAttribute(ints("nodes_falseleafs", 1, 1, 0))
                .addAttribute(ints("nodes_missing_value_tracks_true", 1, 0, 0))
                .addAttribute(floats("membership_values", 1, Float.POSITIVE_INFINITY, Float.NaN, 0, -1, Float.NaN))
                .addAttribute(ints("leaf_targetids", 0, 1, 1, 0)).addAttribute(floats("leaf_weights", 10, 20, 30, 40));
    }

    private static NodeProto.Builder constantForest(String output) {
        return node(output, 3, new byte[4], new float[4])
                .addAttribute(ints("tree_roots", 2, 1, 0, 3)).addAttribute(ints("nodes_featureids", 0, 0, 0, 0))
                .addAttribute(ints("nodes_truenodeids", 1, 2, 3, 0)).addAttribute(ints("nodes_falsenodeids", 1, 2, 3, 0))
                .addAttribute(ints("nodes_trueleafs", 1, 1, 1, 1)).addAttribute(ints("nodes_falseleafs", 1, 1, 1, 1))
                .addAttribute(ints("leaf_targetids", 0, 0, 1, 1)).addAttribute(floats("leaf_weights", 0.25f, 0.5f, 0.75f, -0.5f));
    }

    private Path source(String name, GraphProto.Builder graph) throws Exception {
        return Files.write(directory.resolve(name + ".onnx"), ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(5)).build().toByteArray());
    }

    private static ValueInfoProto.Builder port(String name, int width) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.FLOAT32.number).getShapeBuilder();
        shape.addDimBuilder().setDimParam("batch");
        shape.addDimBuilder().setDimValue(width);
        return port;
    }

    private static NodeProto.Builder node(String output, int targets, byte[] modes, float[] splits) {
        return NodeProto.newBuilder().setOpType("TreeEnsemble").setDomain("ai.onnx.ml").addInput("x").addOutput(output)
                .addAttribute(integer("n_targets", targets)).addAttribute(modes(modes)).addAttribute(floats("nodes_splits", splits));
    }

    private static AttributeProto integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value).build();
    }

    private static AttributeProto ints(String name, long... values) {
        var attr = AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS);
        for (long value : values) attr.addInts(value);
        return attr.build();
    }

    private static AttributeProto modes(byte... values) {
        return tensor("nodes_modes", TensorProto.newBuilder().setDataType(OnnxTensor.UINT8.number)
                .addDims(values.length).setRawData(ByteString.copyFrom(values)));
    }

    private static AttributeProto floats(String name, float... values) {
        var data = TensorProto.newBuilder().setDataType(OnnxTensor.FLOAT32.number).addDims(values.length);
        for (float value : values) data.addFloatData(value);
        return tensor(name, data);
    }

    private static AttributeProto halves(String name, float... values) {
        var data = TensorProto.newBuilder().setDataType(OnnxTensor.FLOAT16.number).addDims(values.length);
        for (float value : values) data.addInt32Data(Short.toUnsignedInt(Float.floatToFloat16(value)));
        return tensor(name, data);
    }

    private static AttributeProto tensor(String name, TensorProto.Builder data) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.TENSOR).setT(data).build();
    }

    private static NodeProto.Builder replace(NodeProto.Builder node, AttributeProto attr) {
        for (int i = 0; i < node.getAttributeCount(); i++) {
            if (node.getAttribute(i).getName().equals(attr.getName())) return node.clone().setAttribute(i, attr);
        }
        throw new AssertionError(attr.getName());
    }

    private static void rejects(String message, NodeProto.Builder node, Tensor input, long opset) {
        var error = assertThrows(IllegalArgumentException.class,
                () -> OnnxMl.read(node.build(), List.of(input), opset, null));
        assertTrue(error.getMessage().contains(message), error::getMessage);
    }
}
