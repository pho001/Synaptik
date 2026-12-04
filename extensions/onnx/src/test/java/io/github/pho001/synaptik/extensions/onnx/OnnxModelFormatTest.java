package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.DeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.FunctionProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeDeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ShardingSpecProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import java.util.stream.Stream;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxModelFormatTest {
    private static final String LOCAL = "synaptik.test.functions";
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final Shape MATRIX = Shape.of(2, 3);
    private static final Shape VECTOR = Shape.of(2);
    private static final Shape SCALAR = Shape.scalar();

    @TempDir Path directory;

    @Test void nestedCallsUseTheirOwnOpsetAndPublishMultipleAliasesOfTheSameValue() throws Exception {
        var matrix = OnnxTensor.FLOAT32.descriptor(MATRIX);
        var inner = FunctionProto.newBuilder().setDomain(LOCAL).setName("LegacyAdd").setOverload("along_rows")
                .addInput("x").addInput("b").addOutput("result").addOpsetImport(opset("", 6))
                .addAttributeProto(integer("dim", 0))
                .addNode(node("Add", "result", "x", "b").addAttribute(integer("broadcast", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("axis").setRefAttrName("dim").setType(AttributeType.INT)));
        var outer = FunctionProto.newBuilder().setDomain(LOCAL).setName("Outer")
                .addInput("argument").addInput("bias").addOutput("x").addOpsetImport(opset(LOCAL, 1))
                .addNode(node("LegacyAdd", "x", "argument", "bias").setDomain(LOCAL).setOverload("along_rows"));
        var forward = FunctionProto.newBuilder().setDomain(LOCAL).setName("Forward").addInput("x").addOutput("x");
        var thenBranch = GraphProto.newBuilder().setName("biased")
                .addNode(node("Outer", "then_value", "x", "bias").setDomain(LOCAL)).addOutput(valueInfo("then_value", matrix));
        var elseBranch = GraphProto.newBuilder().setName("negated")
                .addNode(node("Neg", "else_value", "x")).addOutput(valueInfo("else_value", matrix));
        var graph = GraphProto.newBuilder().setName("nested_functions")
                .addInput(valueInfo("choose", OnnxTensor.BOOL.descriptor(SCALAR)))
                .addInput(valueInfo("x", matrix)).addInput(valueInfo("bias", OnnxTensor.FLOAT32.descriptor(VECTOR)))
                .addNode(node("If", "y", "choose").addAttribute(region("then_branch", thenBranch)).addAttribute(region("else_branch", elseBranch)))
                .addNode(node("Forward", "alias", "y").setDomain(LOCAL))
                .addOutput(valueInfo("y", matrix)).addOutput(valueInfo("alias", matrix));
        var model = model(graph).addOpsetImport(opset(LOCAL, 1)).addFunctions(inner).addFunctions(outer).addFunctions(forward);
        var matrixValue = HostValue.floats(MATRIX, 1, 2, 3, 4, 5, 6);
        var vectorValue = HostValue.floats(VECTOR, 10, 20);
        var condition = HostValue.copyOf(OnnxTensor.BOOL.descriptor(SCALAR), new byte[]{1});
        roundTrip(model, List.of(condition, matrixValue, vectorValue), values -> {
            assertArrayEquals(new float[]{11, 12, 13, 24, 25, 26}, values.getFirst().toFloatArray());
            assertArrayEquals(values.getFirst().toFloatArray(), values.getLast().toFloatArray());
        });
    }

    @Test void sparseCoordinatesAndLinearIndicesKeepValuesAndImplicitZeroesAcrossArtifact() throws Exception {
        var matrix = OnnxTensor.FLOAT32.descriptor(MATRIX);
        var sparse = sparse("a", List.of(0L, 1L, 1L, 2L), true, 2, 5);
        var constant = sparse("", List.of(0L, 4L, 5L), false, 3, 4, 7);
        var graph = GraphProto.newBuilder().setName("sparse_weights").addSparseInitializer(sparse)
                .addSparseInitializer(sparse("zeroes", List.of(), true))
                .addNode(node("Constant", "b").addAttribute(AttributeProto.newBuilder().setName("sparse_value")
                        .setType(AttributeType.SPARSE_TENSOR).setSparseTensor(constant)))
                .addNode(node("Add", "y", "a", "b"))
                .addOutput(valueInfo("y", matrix)).addOutput(valueInfo("zeroes", matrix));
        roundTrip(model(graph), List.of(), values -> {
            assertArrayEquals(new float[]{3, 2, 0, 0, 4, 12}, values.getFirst().toFloatArray());
            assertArrayEquals(new float[6], values.getLast().toFloatArray());
        });
    }

    @Test void rejectsNoncanonicalSparseIndicesBeforePublishingState() throws Exception {
        var graph = GraphProto.newBuilder().setName("bad_sparse")
                .addSparseInitializer(sparse("a", List.of(1L, 1L), false, 2, 5))
                .addOutput(valueInfo("a", OnnxTensor.FLOAT32.descriptor(MATRIX)));
        var source = directory.resolve("invalid.onnx");
        Files.write(source, model(graph).build().toByteArray());
        var failure = assertThrows(IOException.class, () -> Onnx.read(source));
        assertTrue(failure.getMessage().contains("Sparse indices must be strictly increasing"), failure::getMessage);
    }

    @Test void adamUsesStepBiasCorrectionAndPostUpdateRegularizationWithExplicitState() throws Exception {
        var scalar = OnnxTensor.FLOAT64.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("adam_step")
                .addInput(valueInfo("rate", scalar)).addInput(valueInfo("step", OnnxTensor.INT64.descriptor(SCALAR)));
        for (var input : List.of("parameter", "gradient", "moment", "squared")) graph.addInput(valueInfo(input, scalar));
        graph.addNode(NodeProto.newBuilder().setOpType("Adam").setDomain(TRAINING)
                .addAllInput(List.of("rate", "step", "parameter", "gradient", "moment", "squared"))
                .addAllOutput(List.of("next_parameter", "next_moment", "next_squared"))
                .addAttribute(real("alpha", 0.5f)).addAttribute(real("beta", 0.75f))
                .addAttribute(real("epsilon", 0.5f)).addAttribute(real("norm_coefficient_post", 0.25f)));
        for (var output : List.of("next_parameter", "next_moment", "next_squared")) graph.addOutput(valueInfo(output, scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(number(.5), HostValue.longs(SCALAR, 2), number(4), number(-2), number(4), number(4)), values -> {
                    assertArrayEquals(new double[]{(4 - .5 * Math.sqrt(1 - .75 * .75) / .75 / 2.5) * .75},
                            values.get(0).toDoubleArray(), 1e-12);
                    assertArrayEquals(new double[]{1}, values.get(1).toDoubleArray());
                    assertArrayEquals(new double[]{4}, values.get(2).toDoubleArray());
                });
    }

    @Test void gradientUsesItsLexicalValueNamesAndAnIndependentEvaluationPoint() throws Exception {
        var descriptor = OnnxTensor.FLOAT64.descriptor(SCALAR);
        var derivative = FunctionProto.newBuilder().setDomain(LOCAL).setName("Derivative")
                .addAllInput(List.of("input", "bias", "at")).addOutput("result")
                .addOpsetImport(opset("", 17)).addOpsetImport(opset(TRAINING, 1))
                .addNode(node("Identity", "w", "input"))
                .addNode(node("Mul", "squared", "w", "w"))
                .addNode(node("Mul", "cube", "squared", "w"))
                .addNode(node("Add", "loss", "cube", "bias"))
                .addNode(node("Gradient", "result", "at", "bias").setDomain(TRAINING).addOutput("")
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("w")).addStrings(ByteString.copyFromUtf8("bias")))
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss"))));
        var graph = GraphProto.newBuilder().setName("gradient_with_override");
        for (var input : List.of("original", "bias", "evaluation")) graph.addInput(valueInfo(input, descriptor));
        graph.addNode(node("Derivative", "y", "original", "bias", "evaluation").setDomain(LOCAL)).addOutput(valueInfo("y", descriptor));
        roundTrip(model(graph).addOpsetImport(opset(LOCAL, 1)).addFunctions(derivative),
                List.of(number(8), number(12), number(3)),
                values -> assertArrayEquals(new double[]{27}, values.getFirst().toDoubleArray(), 1e-12));
    }

    @Test void softmaxOfBroadcastKeepsTheIntermediateIndependentAtTheGradientPoint() throws Exception {
        var vector = Shape.of(3);
        var descriptor = OnnxTensor.FLOAT64.descriptor(vector);
        var graph = GraphProto.newBuilder().setName("softmax_after_expand")
                .addInput(valueInfo("source", OnnxTensor.FLOAT64.descriptor(Shape.of(1))))
                .addInput(valueInfo("replacement", descriptor))
                .addInitializer(tensor("shape", OnnxTensor.INT64, Shape.of(1)).addInt64Data(3))
                .addNode(node("Expand", "expanded", "source", "shape"))
                .addNode(node("Softmax", "probabilities", "expanded").addAttribute(integer("axis", 0)))
                .addNode(node("Gradient", "jacobian", "replacement").setDomain(TRAINING)
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("expanded")))
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("probabilities"))))
                .addOutput(valueInfo("probabilities", descriptor))
                .addOutput(valueInfo("jacobian", OnnxTensor.FLOAT64.descriptor(Shape.of(3, 3))));
        var point = HostValue.doubles(vector, 0, Math.log(2), Math.log(3));
        var expected = new double[]{5.0 / 36, -1.0 / 18, -1.0 / 12,
                -1.0 / 18, 2.0 / 9, -1.0 / 6, -1.0 / 12, -1.0 / 6, .25};
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)), List.of(
                new InferenceExample(List.of(HostValue.doubles(Shape.of(1), 8), point), values -> {
                    assertArrayEquals(new double[]{1.0 / 3, 1.0 / 3, 1.0 / 3}, values.getFirst().toDoubleArray(), 1e-12);
                    assertArrayEquals(expected, values.getLast().toDoubleArray(), 1e-12);
                }),
                new InferenceExample(List.of(HostValue.doubles(Shape.of(1), Double.POSITIVE_INFINITY), point), values -> {
                    assertArrayEquals(new double[]{Double.NaN, Double.NaN, Double.NaN}, values.getFirst().toDoubleArray(), 0);
                    assertArrayEquals(expected, values.getLast().toDoubleArray(), 1e-12);
                })));
    }

    @Test void nonScalarGradientBuildsTheJacobianAtTheReplacementInput() throws Exception {
        var matrix = OnnxTensor.FLOAT64.descriptor(Shape.of(2, 2));
        var vector = OnnxTensor.FLOAT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("jacobian")
                .addInput(valueInfo("x", vector)).addInput(valueInfo("replacement", vector))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Gradient", "J", "replacement").setDomain(TRAINING)
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("square"))))
                .addOutput(valueInfo("J", matrix));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.doubles(Shape.of(2), 10, 20), HostValue.doubles(Shape.of(2), 3, -2)),
                values -> assertArrayEquals(new double[]{6, 0, 0, -4}, values.getFirst().toDoubleArray(), 0d));
    }

    @Test void gradientRecoversAnIntermediateRankAtTheReplacementPoint() throws Exception {
        var vector = OnnxTensor.FLOAT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("gradient_rank_recovery")
                .addInput(valueInfo("source", vector)).addInput(valueInfo("replacement", vector))
                .addInput(valueInfo("requested", OnnxTensor.INT64.descriptor(Shape.ofDimensions(new DynamicDimension("rank")))))
                .addNode(node("Reshape", "unknown_rank", "source", "requested"))
                .addNode(node("Mul", "square", "unknown_rank", "unknown_rank"))
                .addNode(gradient("J", "square", "unknown_rank", "replacement"))
                .addOutput(valueInfo("J", OnnxTensor.FLOAT64.descriptor(Shape.of(2, 2))));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.doubles(Shape.of(2), 10, 20), HostValue.doubles(Shape.of(2), 3, -2),
                        HostValue.longs(Shape.of(2), 1, 2)),
                values -> assertArrayEquals(new double[]{6, 0, 0, -4}, values.getFirst().toDoubleArray(), 0d));
        graph.setNode(2, gradient("J", "square", "unknown_rank", "unknown_rank"))
                .addInitializer(tensor("flatten", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addNode(node("Reshape", "lanes", "J", "flatten"))
                .addNode(node("Shape", "published_shape", "J"))
                .setOutput(0, valueInfo("lanes", OnnxTensor.FLOAT64.descriptor(Shape.of(4))))
                .addOutput(valueInfo("published_shape", OnnxTensor.INT64.descriptor(
                        Shape.ofDimensions(new DynamicDimension("gradient_rank")))));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.doubles(Shape.of(2), 3, -2), HostValue.doubles(Shape.of(2), 10, 20),
                        HostValue.longs(Shape.of(2), 1, 2)),
                values -> {
                    assertArrayEquals(new long[]{1, 2, 1, 2}, values.getLast().toLongArray());
                    assertArrayEquals(new double[]{6, 0, 0, -4}, values.getFirst().toDoubleArray(), 0d);
                });
    }

    @Test void runtimeRankGradientReversesBroadcastForJacobianAndTotalSum() throws Exception {
        var variableVector = Shape.ofDimensions(OnnxValueTypes.unknown());
        var vector = OnnxTensor.FLOAT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("runtime_rank_broadcast_gradient")
                .addInput(valueInfo("source", vector)).addInput(valueInfo("weights", vector))
                .addInput(valueInfo("dimensions", OnnxTensor.INT64.descriptor(variableVector)))
                .addInitializer(tensor("flatten", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addNode(node("Reshape", "x", "source", "dimensions"))
                .addNode(node("Mul", "weighted", "x", "weights"))
                .addNode(node("ReduceSum", "sum", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "input_sum", "x").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("unit", "input_sum", "x", "x"))
                .addNode(gradient("J", "weighted", "x", "x").addInput("weights")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("weights"))))
                .addNode(gradient("dx", "sum", "x", "x").addInput("weights")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("weights"))))
                .addNode(node("Reshape", "jacobian", "J", "flatten"))
                .addNode(node("Reshape", "derivative", "dx", "flatten"))
                .addNode(node("Reshape", "unit_derivative", "unit", "flatten"))
                .addNode(node("Shape", "jacobian_shape", "J"))
                .addNode(node("Shape", "derivative_shape", "dx"))
                .addOutput(valueInfo("jacobian", OnnxTensor.FLOAT64.descriptor(variableVector)))
                .addOutput(valueInfo("derivative", vector))
                .addOutput(valueInfo("jacobian_shape", OnnxTensor.INT64.descriptor(variableVector)))
                .addOutput(valueInfo("derivative_shape", OnnxTensor.INT64.descriptor(variableVector)));
        graph.addOutput(valueInfo("unit_derivative", vector));
        var source = HostValue.doubles(Shape.of(2), 2, 3);
        var weights = HostValue.doubles(Shape.of(2), 5, 7);
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)), List.of(
                new InferenceExample(List.of(source, weights, HostValue.longs(Shape.of(2), 2, 1)), values -> {
                    assertArrayEquals(new double[]{5, 0, 7, 0, 0, 5, 0, 7}, values.get(0).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{12, 12}, values.get(1).toDoubleArray(), 0d);
                    assertArrayEquals(new long[]{2, 2, 2, 1}, values.get(2).toLongArray());
                    assertArrayEquals(new long[]{2, 1}, values.get(3).toLongArray());
                    assertArrayEquals(new double[]{1, 1}, values.get(4).toDoubleArray(), 0d);
                }),
                new InferenceExample(List.of(source, weights, HostValue.longs(Shape.of(1), 2)), values -> {
                    assertArrayEquals(new double[]{5, 0, 0, 7}, values.get(0).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{5, 7}, values.get(1).toDoubleArray(), 0d);
                    assertArrayEquals(new long[]{2, 2}, values.get(2).toLongArray());
                    assertArrayEquals(new long[]{2}, values.get(3).toLongArray());
                    assertArrayEquals(new double[]{1, 1}, values.get(4).toDoubleArray(), 0d);
                })));
    }

    @Test void runtimeRankGradientGroupsBroadcastContributionsByTheSelectedAxis() throws Exception {
        var vector = OnnxTensor.FLOAT64.descriptor(Shape.of(2));
        var axis = OnnxTensor.INT64.descriptor(Shape.of(1));
        var variable = Shape.ofDimensions(new DynamicDimension("rank"));
        var graph = GraphProto.newBuilder().setName("runtime_rank_reduction_gradient")
                .addInput(valueInfo("source", vector)).addInput(valueInfo("weights", vector))
                .addInput(valueInfo("dimensions", OnnxTensor.INT64.descriptor(variable))).addInput(valueInfo("axes", axis))
                .addInitializer(tensor("flatten", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addNode(node("Reshape", "x", "source", "dimensions"))
                .addNode(node("Mul", "weighted", "x", "weights"))
                .addNode(node("ReduceSum", "target", "weighted", "axes").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("J", "target", "x", "x").addInput("weights").addInput("axes")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("weights")).addStrings(ByteString.copyFromUtf8("axes"))))
                .addNode(node("Reshape", "lanes", "J", "flatten"))
                .addNode(node("Shape", "result_shape", "J"))
                .addOutput(valueInfo("lanes", OnnxTensor.FLOAT64.descriptor(Shape.of(4))))
                .addOutput(valueInfo("result_shape", OnnxTensor.INT64.descriptor(Shape.of(3))));
        var source = HostValue.doubles(Shape.of(2), 2, 3);
        var weights = HostValue.doubles(Shape.of(2), 5, 7);
        var dimensions = HostValue.longs(Shape.of(2), 2, 1);
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)), List.of(
                new InferenceExample(List.of(source, weights, dimensions, HostValue.longs(Shape.of(1), 0)), values -> {
                    assertArrayEquals(new double[]{5, 5, 7, 7}, values.getFirst().toDoubleArray(), 0d);
                    assertArrayEquals(new long[]{2, 2, 1}, values.getLast().toLongArray());
                }),
                new InferenceExample(List.of(source, weights, dimensions, HostValue.longs(Shape.of(1), -1)), values -> {
                    assertArrayEquals(new double[]{12, 0, 0, 12}, values.getFirst().toDoubleArray(), 0d);
                    assertArrayEquals(new long[]{2, 2, 1}, values.getLast().toLongArray());
                })));
    }

    @Test void cumulativeGradientUsesTheAxisAndZerosAtTheReplacementPoint() throws Exception {
        var matrix = Shape.of(2, 3);
        var descriptor = OnnxTensor.FLOAT64.descriptor(matrix);
        var graph = GraphProto.newBuilder().setName("cumulative_gradient")
                .addInput(valueInfo("x", descriptor)).addInput(valueInfo("point", descriptor))
                .addInput(valueInfo("axis_at_point", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInitializer(tensor("axis", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addNode(node("CumProd", "prefix", "x", "axis"))
                .addNode(node("ReduceSum", "loss", "prefix").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "point").addInput("axis_at_point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("axis"))))
                .addOutput(valueInfo("dx", descriptor));
        var original = HostValue.doubles(matrix, 13, 17, 19, 23, 29, 31);
        var point = HostValue.doubles(matrix, 2, 0, 3, 5, 7, 11);
        roundTrip(model(graph).setOpsetImport(0, opset("", 26)).addOpsetImport(opset(TRAINING, 1)), List.of(
                new InferenceExample(List.of(original, point, HostValue.longs(SCALAR, -1)), values ->
                        assertArrayEquals(new double[]{1, 8, 0, 85, 60, 35}, values.getFirst().toDoubleArray(), 0)),
                new InferenceExample(List.of(original, point, HostValue.longs(SCALAR, 0)), values ->
                        assertArrayEquals(new double[]{6, 8, 12, 2, 0, 3}, values.getFirst().toDoubleArray(), 0))));
    }

    @Test void runtimeRankGradientDifferentiatesVectorAndBatchedMatmul() throws Exception {
        var sourceA = OnnxTensor.FLOAT64.descriptor(Shape.of(4));
        var vector = Shape.ofDimensions(OnnxValueTypes.unknown());
        var sourceB = OnnxTensor.FLOAT64.descriptor(vector);
        var dims = OnnxTensor.INT64.descriptor(vector);
        var graph = GraphProto.newBuilder().setName("runtime_rank_matmul_gradient")
                .addInput(valueInfo("lhs", sourceA)).addInput(valueInfo("rhs", sourceB))
                .addInput(valueInfo("left_shape", dims)).addInput(valueInfo("right_shape", dims))
                .addInitializer(tensor("flatten", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addNode(node("Reshape", "a", "lhs", "left_shape")).addNode(node("Reshape", "b", "rhs", "right_shape"))
                .addNode(node("MatMul", "product", "a", "b"))
                .addNode(node("ReduceSum", "total", "product").addAttribute(integer("keepdims", 0)))
                .addNode(matmulGradient("product", "ja", "jb"))
                .addNode(matmulGradient("total", "da", "db"))
                .addNode(node("Mul", "square", "product", "product"))
                .addNode(node("ReduceSum", "loss", "square").addAttribute(integer("keepdims", 0)))
                .addNode(matmulGradient("loss", "dla", "dlb"))
                .addNode(matmulGradient("square", "jsa", "jsb"))
                .addNode(node("Shape", "ja_shape", "ja"))
                .addNode(node("Shape", "jb_shape", "jb"));
        for (var output : List.of("ja", "jb", "da", "db", "dla", "dlb", "jsa", "jsb")) {
            var flat = output + "_flat";
            graph.addNode(node("Reshape", flat, output, "flatten")).addOutput(valueInfo(flat, sourceB));
        }
        graph.addOutput(valueInfo("ja_shape", dims)).addOutput(valueInfo("jb_shape", dims));
        var left = HostValue.doubles(Shape.of(4), 1, 2, 3, 4);
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)), List.of(
                new InferenceExample(List.of(left, HostValue.doubles(Shape.of(2), 5, 6),
                        HostValue.longs(Shape.of(2), 2, 2), HostValue.longs(Shape.of(1), 2)), values -> {
                    assertArrayEquals(new double[]{5, 6, 0, 0, 0, 0, 5, 6}, values.get(0).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{1, 2, 3, 4}, values.get(1).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{5, 6, 5, 6}, values.get(2).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{4, 6}, values.get(3).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{170, 204, 390, 468}, values.get(4).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{268, 380}, values.get(5).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{170, 204, 0, 0, 0, 0, 390, 468}, values.get(6).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{34, 68, 234, 312}, values.get(7).toDoubleArray(), 0d);
                    assertArrayEquals(new long[]{2, 2, 2}, values.get(8).toLongArray());
                    assertArrayEquals(new long[]{2, 2}, values.get(9).toLongArray());
                }),
                new InferenceExample(List.of(left, HostValue.doubles(Shape.of(4), 5, 6, 7, 8),
                        HostValue.longs(Shape.of(3), 2, 1, 2), HostValue.longs(Shape.of(2), 2, 2)), values -> {
                    assertArrayEquals(new double[]{5, 7, 0, 0, 6, 8, 0, 0, 0, 0, 5, 7, 0, 0, 6, 8},
                            values.get(0).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{1, 0, 2, 0, 0, 1, 0, 2, 3, 0, 4, 0, 0, 3, 0, 4},
                            values.get(1).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{11, 15, 11, 15}, values.get(2).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{4, 4, 6, 6}, values.get(3).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{454, 618, 1030, 1402}, values.get(4).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{296, 344, 420, 488}, values.get(5).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{190, 266, 0, 0, 264, 352, 0, 0, 0, 0, 430, 602, 0, 0, 600, 800},
                            values.get(6).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{38, 0, 76, 0, 0, 44, 0, 88, 258, 0, 344, 0, 0, 300, 0, 400},
                            values.get(7).toDoubleArray(), 0d);
                    assertArrayEquals(new long[]{2, 1, 2, 2, 1, 2}, values.get(8).toLongArray());
                    assertArrayEquals(new long[]{2, 1, 2, 2, 2}, values.get(9).toLongArray());
                })));
    }

    @Test void runtimeRankGradientJoinsMatmulAndBroadcastResidualPaths() throws Exception {
        var f64 = OnnxTensor.FLOAT64;
        var dims = OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var output = f64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var graph = GraphProto.newBuilder().setName("runtime_rank_residual_gradient")
                .addInput(valueInfo("source", f64.descriptor(Shape.of(4)))).addInput(valueInfo("dims", dims))
                .addInput(valueInfo("b", f64.descriptor(Shape.of(2)))).addInput(valueInfo("bias", f64.descriptor(Shape.of(2, 1))))
                .addInitializer(tensor("flatten", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addNode(node("Reshape", "a", "source", "dims"))
                .addNode(node("MatMul", "product", "a", "b"))
                .addNode(node("Add", "biased", "product", "bias"))
                .addNode(node("Add", "residual", "biased", "a"))
                .addNode(node("ReduceSum", "loss", "residual").addAttribute(integer("keepdims", 0)));
        var names = List.of("a", "b", "bias");
        for (var target : List.of("loss", "residual")) {
            var targets = names.stream().map(name -> target + "_" + name).toList();
            graph.addNode(NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient")
                    .addAllInput(names).addAllOutput(targets)
                    .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                            .addAllStrings(names.stream().map(ByteString::copyFromUtf8).toList()))
                    .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                            .setS(ByteString.copyFromUtf8(target))));
            for (var name : targets) {
                graph.addNode(node("Reshape", name + "_flat", name, "flatten")).addOutput(valueInfo(name + "_flat", output));
            }
        }
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.doubles(Shape.of(4), 1, 2, 3, 4), HostValue.longs(Shape.of(2), 2, 2),
                        HostValue.doubles(Shape.of(2), 5, 6), HostValue.doubles(Shape.of(2, 1), 10, 20)), values -> {
                    assertArrayEquals(new double[]{11, 13, 11, 13}, values.get(0).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{8, 12}, values.get(1).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{2, 2}, values.get(2).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{6, 6, 0, 0, 0, 1, 5, 6, 5, 6, 1, 0, 0, 0, 5, 7},
                            values.get(3).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{1, 2, 3, 4, 1, 2, 3, 4}, values.get(4).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{1, 0, 1, 0, 0, 1, 0, 1}, values.get(5).toDoubleArray(), 0d);
                });
    }

    @Test void runtimeGraphGradientComposesMatmulTransposeGatherAndMean() throws Exception {
        var f64 = OnnxTensor.FLOAT64;
        var variable = Shape.ofDimensions(OnnxValueTypes.unknown());
        var graph = GraphProto.newBuilder().setName("multi_operation_runtime_gradient")
                .addInput(valueInfo("source", f64.descriptor(Shape.of(4))))
                .addInput(valueInfo("dimensions", OnnxTensor.INT64.descriptor(variable)))
                .addInitializer(tensor("w", f64, Shape.of(2, 2)).addAllDoubleData(List.of(2d, 0d, 0d, 3d)))
                .addInitializer(tensor("v", f64, Shape.of(2)).addAllDoubleData(List.of(5d, 7d)))
                .addInitializer(tensor("two", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addInitializer(tensor("flatten", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addInitializer(tensor("positions", OnnxTensor.INT64, Shape.of(3)).addAllInt64Data(List.of(1L, 0L, 1L)))
                .addNode(node("Reshape", "x", "source", "dimensions"))
                .addNode(node("MatMul", "linear", "x", "w"))
                .addNode(node("Mul", "square", "linear", "linear"))
                .addNode(node("Transpose", "transposed", "square"))
                .addNode(node("MatMul", "z", "transposed", "v"))
                .addNode(node("Reshape", "pair", "z", "two"))
                .addNode(node("Gather", "picked", "pair", "positions"))
                .addNode(node("ReduceMean", "loss", "picked").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("J", "picked", "x", "x"))
                .addNode(gradient("dx", "loss", "source", "source").addInput("dimensions")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("dimensions"))))
                .addNode(node("Reshape", "jacobian", "J", "flatten")).addNode(node("Shape", "jacobian_shape", "J"))
                .addOutput(valueInfo("jacobian", f64.descriptor(Shape.of(12))))
                .addOutput(valueInfo("dx", f64.descriptor(Shape.of(4))))
                .addOutput(valueInfo("jacobian_shape", OnnxTensor.INT64.descriptor(variable)));
        var source = HostValue.doubles(Shape.of(4), 1, 2, 4, 5);
        Consumer<List<HostValue>> derivatives = values -> {
            assertArrayEquals(new double[]{0, 180, 0, 630, 40, 0, 224, 0, 0, 180, 0, 630},
                    values.getFirst().toDoubleArray(), 0d);
            assertArrayEquals(new double[]{40d / 3, 120, 224d / 3, 420}, values.get(1).toDoubleArray(), 1e-12);
        };
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)), List.of(
                new InferenceExample(List.of(source, HostValue.longs(Shape.of(2), 2, 2)), values -> {
                    derivatives.accept(values);
                    assertArrayEquals(new long[]{3, 2, 2}, values.getLast().toLongArray());
                }),
                new InferenceExample(List.of(source, HostValue.longs(Shape.of(3), 2, 1, 2)), values -> {
                    derivatives.accept(values);
                    assertArrayEquals(new long[]{3, 2, 1, 2}, values.getLast().toLongArray());
                })));
    }

    @Test void runtimeGraphGradientDifferentiatesAnIndexedAdjointAgain() throws Exception {
        var f64 = OnnxTensor.FLOAT64;
        var vector = f64.descriptor(Shape.of(2));
        var dynamicRank = Shape.ofDimensions(OnnxValueTypes.unknown());
        var graph = GraphProto.newBuilder().setName("runtime_hessian")
                .addInput(valueInfo("source", vector))
                .addInput(valueInfo("dimensions", OnnxTensor.INT64.descriptor(dynamicRank)))
                .addInitializer(tensor("two", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addInitializer(tensor("flat", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addInitializer(tensor("indices", OnnxTensor.INT64, Shape.of(3)).addAllInt64Data(List.of(0L, 0L, 1L)))
                .addNode(node("Reshape", "x", "source", "dimensions"))
                .addNode(node("Transpose", "t", "x"))
                .addNode(node("Reshape", "lanes", "t", "two"))
                .addNode(node("Gather", "selected", "lanes", "indices"))
                .addNode(node("Mul", "square", "selected", "selected"))
                .addNode(node("ReduceSum", "loss", "square").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("first", "loss", "x", "x"))
                .addNode(gradient("second", "first", "x", "x"))
                .addNode(node("Reshape", "first_flat", "first", "flat"))
                .addNode(node("Reshape", "second_flat", "second", "flat"))
                .addNode(node("Shape", "shape", "second"))
                .addOutput(valueInfo("first_flat", vector))
                .addOutput(valueInfo("second_flat", f64.descriptor(Shape.of(4))))
                .addOutput(valueInfo("shape", OnnxTensor.INT64.descriptor(Shape.of(4))));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.doubles(Shape.of(2), 2, -3), HostValue.longs(Shape.of(2), 1, 2)), values -> {
                    assertArrayEquals(new double[]{8, -6}, values.get(0).toDoubleArray(), 0d);
                    assertArrayEquals(new double[]{4, 0, 0, 2}, values.get(1).toDoubleArray(), 0d);
                    assertArrayEquals(new long[]{1, 2, 1, 2}, values.get(2).toLongArray());
                });
    }

    private static NodeProto.Builder matmulGradient(String target, String left, String right) {
        return NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient")
                .addInput("a").addInput("b").addOutput(left).addOutput(right)
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                        .addStrings(ByteString.copyFromUtf8("a")).addStrings(ByteString.copyFromUtf8("b")))
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8(target)));
    }

    @Test void optimizerSchemaDefaultsKeepZeroAndTinyUpdatesFiniteWithMixedRatePrecision() throws Exception {
        var f64 = OnnxTensor.FLOAT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("default_epsilon")
                .addInput(valueInfo("rate", OnnxTensor.FLOAT32.descriptor(Shape.scalar())))
                .addInput(valueInfo("step", OnnxTensor.INT64.descriptor(Shape.scalar())))
                .addInput(valueInfo("parameter", f64)).addInput(valueInfo("gradient", f64)).addInput(valueInfo("zero", f64))
                .addNode(node("Adagrad", "adagrad_result", "rate", "step", "parameter", "gradient", "zero")
                        .setDomain(TRAINING).addOutput("next_sum"))
                .addNode(node("Adam", "adam_result", "rate", "step", "parameter", "gradient", "zero", "zero")
                        .setDomain(TRAINING).addOutput("next_moment").addOutput("next_square"))
                .addOutput(valueInfo("adagrad_result", f64)).addOutput(valueInfo("adam_result", f64));
        var dims = Shape.of(2);
        double tiny = 1e-8, epsilon = 1e-6f;
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(Shape.scalar(), 0.125f), HostValue.longs(Shape.scalar(), 0),
                        HostValue.doubles(dims, 2, 2), HostValue.doubles(dims, 0, tiny), HostValue.doubles(dims, 0, 0)),
                values -> {
                    double ada = 2 - 0.125 * tiny / (tiny + epsilon);
                    double adam = 2 - 0.125 * (1.0 - 0.9f) * tiny / (Math.sqrt(1.0 - 0.999f) * tiny + epsilon);
                    assertArrayEquals(new double[]{2, ada}, values.getFirst().toDoubleArray(), 1e-13);
                    assertArrayEquals(new double[]{2, adam}, values.getLast().toDoubleArray(), 1e-13);
                });
    }

    @Test void gradientReinfersAVectorContractionAtTheEvaluationPoint() throws Exception {
        var vector = OnnxTensor.FLOAT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("gradient_ranked_dot")
                .addInput(valueInfo("source", vector)).addInput(valueInfo("replacement", vector))
                .addInput(valueInfo("weights", vector))
                .addInput(valueInfo("requested", OnnxTensor.INT64.descriptor(Shape.ofDimensions(new DynamicDimension("rank")))))
                .addNode(node("Reshape", "original", "source", "requested"))
                .addNode(node("MatMul", "score", "original", "weights"))
                .addNode(node("Mul", "loss", "score", "score"))
                .addNode(gradient("dx", "loss", "original", "replacement").addInput("weights")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("weights"))))
                .addOutput(valueInfo("dx", vector));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.doubles(Shape.of(2), 10, 20), HostValue.doubles(Shape.of(2), 3, -2),
                        HostValue.doubles(Shape.of(2), 4, 5), HostValue.longs(Shape.of(2), 1, 2)),
                values -> assertArrayEquals(new double[]{16, 20}, values.getFirst().toDoubleArray(), 0d));
    }

    @Test void scalarGradientInvertsARuntimeReshape() throws Exception {
        var vector = OnnxTensor.FLOAT64.descriptor(Shape.of(6));
        var graph = GraphProto.newBuilder().setName("runtime_reshape_gradient")
                .addInput(valueInfo("x", vector)).addInput(valueInfo("replacement", vector))
                .addInput(valueInfo("dimensions", OnnxTensor.INT64.descriptor(Shape.of(2))))
                .addNode(node("Reshape", "reshaped", "x", "dimensions"))
                .addNode(node("Mul", "squared", "reshaped", "reshaped"))
                .addNode(node("ReduceSum", "loss", "squared").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "replacement").addInput("dimensions")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("dimensions"))))
                .addOutput(valueInfo("reshaped", OnnxTensor.FLOAT64.descriptor(Shape.ofDimensions(
                        new DynamicDimension("rows"), new DynamicDimension("columns")))))
                .addOutput(valueInfo("dx", vector));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.doubles(Shape.of(6), 0, 0, 0, 0, 0, 0),
                        HostValue.doubles(Shape.of(6), 1, 2, 3, -4, 5, 6), HostValue.longs(Shape.of(2), 2, 3)),
                values -> assertArrayEquals(new double[]{2, 4, 6, -8, 10, 12}, values.getLast().toDoubleArray(), 0d));
    }

    @Test void gradientOfDescriptorSliceRecomputesTheSymbolicEndAtTheReplacementPoint() throws Exception {
        var vector = OnnxTensor.FLOAT64.descriptor(Shape.ofDimensions(new DynamicDimension("width")));
        var graph = GraphProto.newBuilder().setName("descriptor_slice_gradient")
                .addInput(valueInfo("x", vector)).addInput(valueInfo("replacement", vector))
                .addInitializer(tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(1))
                .addInitializer(tensor("step", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2))
                .addNode(node("Shape", "extent", "x")).addNode(node("Sub", "end", "extent", "start"))
                .addNode(node("Slice", "picked", "x", "start", "end", "", "step"))
                .addNode(node("Mul", "square", "picked", "picked"))
                .addNode(node("ReduceSum", "loss", "square").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "replacement"))
                .addOutput(valueInfo("dx", vector));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)), List.of(
                new InferenceExample(List.of(HostValue.doubles(Shape.of(6), 3, 3, 3, 3, 3, 3),
                        HostValue.doubles(Shape.of(6), 1, 2, 3, -4, 5, 6)),
                        values -> assertArrayEquals(new double[]{0, 4, 0, -8, 0, 0}, values.getFirst().toDoubleArray(), 0d)),
                new InferenceExample(List.of(HostValue.doubles(Shape.of(1), 0), HostValue.doubles(Shape.of(1), Double.NaN)),
                        values -> assertArrayEquals(new double[]{0}, values.getFirst().toDoubleArray(), 0d))));
    }

    @Test void treatsTheShapeOfARuntimeConstantAsNondifferentiable() throws Exception {
        var scalar = OnnxTensor.FLOAT64.descriptor(SCALAR);
        var emptyShape = Shape.of(0);
        var graph = GraphProto.newBuilder().setName("runtime_fill_gradient").addInput(valueInfo("x", scalar))
                .addInput(valueInfo("dimensions", OnnxTensor.INT64.descriptor(emptyShape)))
                .addNode(node("ConstantOfShape", "factor", "dimensions")
                        .addAttribute(AttributeProto.newBuilder().setName("value").setType(AttributeType.TENSOR)
                                .setT(tensor("", OnnxTensor.FLOAT64, Shape.of(1)).addDoubleData(2))))
                .addNode(node("Mul", "loss", "factor", "x"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("dimensions")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("dimensions"))))
                .addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(number(3), HostValue.longs(emptyShape)),
                values -> assertArrayEquals(new double[]{2}, values.getFirst().toDoubleArray(), 0d));
    }

    @Test void gradientOfUniformConvolutionKeepsTheWeightsAsAnIndependentPoint() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var input = Shape.of(1, 1, 2);
        var filter = Shape.of(2, 1, 1);
        var graph = GraphProto.newBuilder().setName("uniform_filter_gradient")
                .addInput(valueInfo("x", type.descriptor(input)))
                .addInput(valueInfo("evaluation", type.descriptor(filter)))
                .addInitializer(tensor("shape", OnnxTensor.INT64, Shape.of(3)).addAllInt64Data(List.of(2L, 1L, 1L)))
                .addNode(node("ConstantOfShape", "weight", "shape")
                        .addAttribute(AttributeProto.newBuilder().setName("value").setType(AttributeType.TENSOR)
                                .setT(tensor("", type, Shape.of(1)).addFloatData(2))))
                .addNode(node("Conv", "y", "x", "weight"))
                .addNode(node("Mul", "square", "y", "y"))
                .addNode(node("ReduceSum", "loss", "square").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dw", "loss", "weight", "evaluation").addInput("x")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x"))))
                .addOutput(valueInfo("y", type.descriptor(Shape.of(1, 2, 2))))
                .addOutput(valueInfo("dw", type.descriptor(filter)));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(input, 1, 2), HostValue.floats(filter, -3, 5)), values -> {
                    assertArrayEquals(new float[]{2, 4, 2, 4}, values.getFirst().toFloatArray());
                    assertArrayEquals(new float[]{-30, 50}, values.getLast().toFloatArray());
                });
    }

    @Test void gradientOfSameLowerConvolutionUsesTheReplacementWidth() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var before = Shape.of(1, 1, 4);
        var after = Shape.of(1, 1, 5);
        var graph = GraphProto.newBuilder().setName("replacement_convolution")
                .addInput(valueInfo("x", type.descriptor(Shape.ofDimensions(before.dimension(0), before.dimension(1),
                        new DynamicDimension("width")))))
                .addInput(valueInfo("point", type.descriptor(after)))
                .addInitializer(tensor("filter", type, Shape.of(1, 1, 2)).addFloatData(2).addFloatData(3))
                .addNode(node("Conv", "y", "x", "filter")
                        .addAttribute(AttributeProto.newBuilder().setName("auto_pad").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("SAME_LOWER")))
                        .addAttribute(AttributeProto.newBuilder().setName("strides").setType(AttributeType.INTS).addInts(2)))
                .addNode(node("MaxPool", "pooled", "y").addOutput("")
                        .addAttribute(AttributeProto.newBuilder().setName("kernel_shape").setType(AttributeType.INTS).addInts(2)))
                .addNode(node("ReduceSum", "loss", "pooled").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "point"))
                .addOutput(valueInfo("dx", type.descriptor(after)));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(before, 1, 2, 3, 4), HostValue.floats(after, 5, 6, 7, 8, 9)),
                values -> assertArrayEquals(new float[]{0, 2, 3, 2, 3}, values.getFirst().toFloatArray(), 0));
    }

    @Test void gradientOfResizeReadsTheReplacementSizesInsteadOfTheFoldedSizes() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var shape = Shape.of(2);
        var sizes = OnnxTensor.INT64.descriptor(Shape.of(1));
        var graph = GraphProto.newBuilder().setName("replacement_resize")
                .addInput(valueInfo("x", type.descriptor(shape)))
                .addInput(valueInfo("point", sizes))
                .addInitializer(tensor("sizes", OnnxTensor.INT64, Shape.of(1)).addInt64Data(4))
                .addNode(node("Resize", "y", "x", "", "", "sizes")
                        .addAttribute(AttributeProto.newBuilder().setName("coordinate_transformation_mode")
                                .setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("asymmetric")))
                        .addAttribute(AttributeProto.newBuilder().setName("nearest_mode").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("floor"))))
                .addNode(node("ReduceSum", "loss", "y").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "x").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("sizes"))))
                .addOutput(valueInfo("dx", type.descriptor(shape)));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(shape, 2, 5), HostValue.longs(Shape.of(1), 3)),
                values -> assertArrayEquals(new float[]{2, 1}, values.getFirst().toFloatArray(), 0));
    }

    @Test void gradientOfAffineGridUsesTheReplacementSpatialSizes() throws Exception {
        var theta = Shape.of(1, 2, 3);
        var sizes = Shape.of(4);
        var type = OnnxTensor.FLOAT32;
        var graph = GraphProto.newBuilder().setName("replacement_affine_grid")
                .addInput(valueInfo("theta", type.descriptor(theta)))
                .addInput(valueInfo("point", OnnxTensor.INT64.descriptor(sizes)))
                .addInitializer(tensor("sizes", OnnxTensor.INT64, sizes).addAllInt64Data(List.of(1L, 1L, 1L, 1L)))
                .addNode(node("AffineGrid", "grid", "theta", "sizes"))
                .addNode(node("ReduceSum", "loss", "grid").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dtheta", "loss", "theta", "theta").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("sizes"))))
                .addOutput(valueInfo("dtheta", type.descriptor(theta)));
        roundTrip(model(graph).setOpsetImport(0, opset("", 20)).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(theta, 1, 0, 0, 0, 1, 0), HostValue.longs(sizes, 1, 1, 2, 3)),
                values -> assertArrayEquals(new float[]{0, 0, 6, 0, 0, 6}, values.getFirst().toFloatArray(), 1e-6f));
    }

    @Test void gradientOfDeformConvUsesTheReplacementOffsetsWithAnOmittedBias() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var shape = Shape.of(1, 1, 3);
        var graph = GraphProto.newBuilder().setName("replacement_deformable_convolution")
                .addInput(valueInfo("x", type.descriptor(shape)))
                .addInput(valueInfo("point", type.descriptor(shape)))
                .addInitializer(tensor("w", type, Shape.of(1, 1, 1)).addFloatData(2))
                .addInitializer(tensor("offset", type, shape).addFloatData(0).addFloatData(0).addFloatData(0))
                .addInitializer(tensor("mask", type, shape).addFloatData(0.5f).addFloatData(0.5f).addFloatData(0.5f))
                .addNode(node("DeformConv", "y", "x", "w", "offset", "", "mask"))
                .addNode(node("ReduceSum", "loss", "y").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "x").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("offset"))))
                .addOutput(valueInfo("dx", type.descriptor(shape)));
        roundTrip(model(graph).setOpsetImport(0, opset("", 20)).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(shape, 2, 6, 12), HostValue.floats(shape, 0.5f, 0.5f, 0.5f)),
                values -> assertArrayEquals(new float[]{0.5f, 1, 1}, values.getFirst().toFloatArray(), 1e-6f));
    }

    @Test void gradientOfMaxUnpoolUsesTheReplacementCropAndKeepsOnlyFinalWriters() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var pooled = Shape.of(1, 2, 2);
        var sizes = Shape.of(3);
        var graph = GraphProto.newBuilder().setName("replacement_unpool")
                .addInput(valueInfo("x", type.descriptor(pooled)))
                .addInput(valueInfo("point", OnnxTensor.INT64.descriptor(sizes)))
                .addInitializer(tensor("indices", OnnxTensor.INT64, pooled).addAllInt64Data(List.of(0L, 0L, 5L, 7L)))
                .addInitializer(tensor("sizes", OnnxTensor.INT64, sizes).addAllInt64Data(List.of(1L, 2L, 4L)))
                .addNode(node("MaxUnpool", "y", "x", "indices", "sizes")
                        .addAttribute(AttributeProto.newBuilder().setName("kernel_shape").setType(AttributeType.INTS).addInts(2))
                        .addAttribute(AttributeProto.newBuilder().setName("strides").setType(AttributeType.INTS).addInts(2)))
                .addNode(node("ReduceSum", "loss", "y").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "x").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("sizes"))))
                .addOutput(valueInfo("dx", type.descriptor(pooled)));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(pooled, 4, 5, 6, 7), HostValue.longs(sizes, 1, 2, 3)),
                values -> assertArrayEquals(new float[]{0, 1, 1, 0}, values.getFirst().toFloatArray(), 0));
    }

    @Test void gradientOfInferenceDropoutUsesAnAllTrueMaskAtTheReplacementWidth() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var point = Shape.of(3);
        var graph = GraphProto.newBuilder().setName("replacement_dropout_mask")
                .addInput(valueInfo("x", type.descriptor(Shape.ofDimensions(new DynamicDimension("width")))))
                .addInput(valueInfo("point", type.descriptor(point)))
                .addNode(node("Dropout", "y", "x").addOutput("mask"))
                .addNode(node("Cast", "mask_float", "mask").addAttribute(integer("to", type.number)))
                .addNode(node("Mul", "square", "y", "y"))
                .addNode(node("Mul", "masked", "square", "mask_float"))
                .addNode(node("ReduceSum", "loss", "masked").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("dx", "loss", "x", "point"))
                .addOutput(valueInfo("dx", type.descriptor(point)));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(Shape.of(2), -4, 9), HostValue.floats(point, -2, 1, 3)),
                values -> assertArrayEquals(new float[]{-4, 2, 6}, values.getFirst().toFloatArray(), 0));
    }

    @Test void gradientGetsTheWeightFromArgMaxAtTheReplacementPoint() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var shape = Shape.of(3);
        var graph = GraphProto.newBuilder().setName("replacement_weight")
                .addInput(valueInfo("x", type.descriptor(SCALAR)))
                .addInput(valueInfo("scores", type.descriptor(Shape.ofDimensions(new DynamicDimension("candidates")))))
                .addInput(valueInfo("point", type.descriptor(shape)))
                .addInitializer(tensor("weights", type, shape).addFloatData(2).addFloatData(3).addFloatData(7))
                .addNode(node("ArgMax", "index", "scores").addAttribute(integer("axis", -1))
                        .addAttribute(integer("keepdims", 0)).addAttribute(integer("select_last_index", 1)))
                .addNode(node("Gather", "scale", "weights", "index"))
                .addNode(node("Mul", "y", "x", "scale"))
                .addNode(gradient("dx", "y", "x", "x").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("scores"))))
                .addOutput(valueInfo("dx", type.descriptor(SCALAR)));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 4), HostValue.floats(Shape.of(2), 9, 0), HostValue.floats(shape, 0, 5, 5)),
                values -> assertArrayEquals(new float[]{7}, values.getFirst().toFloatArray(), 0));
    }

    @Test void gradientOfClipUsesTheNewUpperBoundWithNoLowerBound() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("replacement_clip_bound")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("point", scalar))
                .addInitializer(tensor("upper", type, SCALAR).addFloatData(2))
                .addNode(node("Clip", "y", "x", "", "upper"))
                .addNode(gradient("dx", "y", "x", "x").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("upper"))))
                .addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 3), HostValue.floats(SCALAR, 4)),
                values -> assertArrayEquals(new float[]{1}, values.getFirst().toFloatArray(), 0));
    }

    @Test void gradientUsesLayerNormalizationStatisticWithOmittedMeanAtTheReplacementWidth() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var width = new DynamicDimension("normalization_width");
        var graph = GraphProto.newBuilder().setName("replacement_normalization_statistic")
                .addInput(valueInfo("x", scalar))
                .addInput(valueInfo("data", type.descriptor(Shape.ofDimensions(Shape.of(1).dimension(0), width))))
                .addInput(valueInfo("scale", type.descriptor(Shape.ofDimensions(width))))
                .addInput(valueInfo("new_data", type.descriptor(Shape.of(1, 3))))
                .addInput(valueInfo("new_scale", type.descriptor(Shape.of(3))))
                .addNode(node("LayerNormalization", "normalized", "data", "scale").addOutput("").addOutput("inv_stdev")
                        .addAttribute(AttributeProto.newBuilder().setName("epsilon").setType(AttributeType.FLOAT).setF(0)))
                .addNode(node("ReduceSum", "factor", "inv_stdev").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("new_data").addInput("new_scale")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("data")).addStrings(ByteString.copyFromUtf8("scale"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(Shape.of(1, 2), 1, 5), HostValue.floats(Shape.of(2), 1, 1),
                        HostValue.floats(Shape.of(1, 3), 2, 5, 8), HostValue.floats(Shape.of(3), 1, 1, 1)),
                values -> {
                    assertArrayEquals(new float[]{1}, values.getFirst().toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{(float) (1 / Math.sqrt(6))}, values.getLast().toFloatArray(), 1e-6f);
                });
    }

    @Test void gradientSpecializesTheTriangularContractionAtANewShapeAndDiagonal() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var point = Shape.of(3, 2);
        var original = Shape.ofDimensions(new DynamicDimension("rows"), point.dimension(1));
        var graph = GraphProto.newBuilder().setName("replacement_triangular_contraction")
                .addInput(valueInfo("x", type.descriptor(original)))
                .addInput(valueInfo("point", type.descriptor(point)))
                .addInput(valueInfo("k", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(valueInfo("new_k", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("Trilu", "masked", "x", "k").addAttribute(integer("upper", 0)))
                .addNode(node("Einsum", "loss", "masked")
                        .addAttribute(AttributeProto.newBuilder().setName("equation").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("ij->"))))
                .addNode(gradient("dx", "loss", "x", "point").addInput("new_k")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("k"))))
                .addOutput(valueInfo("loss", type.descriptor(SCALAR)))
                .addOutput(valueInfo("dx", type.descriptor(point)));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4), HostValue.floats(point, 11, 12, 21, 22, 31, 32),
                        HostValue.longs(SCALAR, 0), HostValue.longs(SCALAR, -1)),
                values -> {
                    assertArrayEquals(new float[]{8}, values.getFirst().toFloatArray(), 0);
                    assertArrayEquals(new float[]{0, 0, 1, 0, 1, 1}, values.getLast().toFloatArray(), 0);
                });
    }

    @Test void gradientUsesOnlyTheValidPrefixOfTheReplacementRecurrence() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var point = Shape.of(3, 1, 1);
        var sequence = Shape.ofDimensions(new DynamicDimension("time"), point.dimension(1), point.dimension(2));
        var vector = Shape.of(1);
        var weights = Shape.of(1, 1, 1);
        var scalar = type.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("replacement_recurrent_prefix")
                .addInput(valueInfo("x", scalar))
                .addInput(valueInfo("sequence", type.descriptor(sequence)))
                .addInput(valueInfo("lengths", OnnxTensor.INT32.descriptor(vector)))
                .addInput(valueInfo("point", type.descriptor(point)))
                .addInput(valueInfo("point_lengths", OnnxTensor.INT32.descriptor(vector)))
                .addInitializer(tensor("w", type, weights).addFloatData(2))
                .addInitializer(tensor("r", type, weights).addFloatData(0))
                .addNode(node("RNN", "", "sequence", "w", "r", "", "lengths").addOutput("last")
                        .addAttribute(AttributeProto.newBuilder().setName("activations").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("Relu"))))
                .addNode(node("ReduceSum", "factor", "last").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("point").addInput("point_lengths")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("sequence")).addStrings(ByteString.copyFromUtf8("lengths"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(Shape.of(2, 1, 1), 1, 8), HostValue.ints(vector, 0),
                        HostValue.floats(point, -1, 3, 7), HostValue.ints(vector, 2)),
                values -> {
                    assertArrayEquals(new float[]{0}, values.getFirst().toFloatArray(), 0);
                    assertArrayEquals(new float[]{6}, values.getLast().toFloatArray(), 0);
                });
    }

    @Test void gradientUsesTheReplacementClassWeightsAndIgnoresOnlyTheDeclaredLabel() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var labels = OnnxTensor.INT64.descriptor(Shape.of(2));
        var classCount = new DynamicDimension("classes");
        var point = Shape.of(2, 3);
        var scores = Shape.ofDimensions(point.dimension(0), classCount);
        var graph = GraphProto.newBuilder().setName("replacement_weighted_classification")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("scores", type.descriptor(scores)))
                .addInput(valueInfo("labels", labels)).addInput(valueInfo("weights", type.descriptor(Shape.ofDimensions(classCount))))
                .addInput(valueInfo("new_scores", type.descriptor(point))).addInput(valueInfo("new_labels", labels))
                .addInput(valueInfo("new_weights", type.descriptor(Shape.of(3))))
                .addNode(node("NegativeLogLikelihoodLoss", "factor", "scores", "labels", "weights")
                        .addAttribute(integer("ignore_index", -7)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("new_scores").addInput("new_labels").addInput("new_weights")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("scores")).addStrings(ByteString.copyFromUtf8("labels"))
                                .addStrings(ByteString.copyFromUtf8("weights"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(Shape.of(2, 2), -2, -10, -3, -7),
                        HostValue.longs(Shape.of(2), 0, -7), HostValue.floats(Shape.of(2), 1, 4),
                        HostValue.floats(point, -2, -10, -8, -3, -7, -9), HostValue.longs(Shape.of(2), 0, 2),
                        HostValue.floats(Shape.of(3), 1, 7, 6)),
                values -> {
                    assertArrayEquals(new float[]{4}, values.getFirst().toFloatArray(), 0);
                    assertArrayEquals(new float[]{8}, values.getLast().toFloatArray(), 1e-6f);
                });
    }

    @Test void gradientUsesBothAttentionPublicationsAtTheReplacementQueryLength() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var one = Shape.of(1, 1, 1, 1);
        var point = Shape.of(1, 1, 2, 1);
        var query = Shape.ofDimensions(one.dimension(0), one.dimension(1), new DynamicDimension("queries"), one.dimension(3));
        var graph = GraphProto.newBuilder().setName("replacement_attention")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("q", type.descriptor(query)))
                .addInput(valueInfo("k", type.descriptor(one))).addInput(valueInfo("v", type.descriptor(one)))
                .addInput(valueInfo("new_q", type.descriptor(point)))
                .addNode(node("Attention", "attended", "q", "k", "v").addOutput("").addOutput("").addOutput("scores")
                        .addAttribute(integer("qk_matmul_output_mode", 0)))
                .addNode(node("ReduceSum", "sum_y", "attended").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "sum_scores", "scores").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "factor", "sum_y", "sum_scores"))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("new_q").addInput("k").addInput("v")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("q")).addStrings(ByteString.copyFromUtf8("k"))
                                .addStrings(ByteString.copyFromUtf8("v"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).setOpsetImport(0, opset("", 23)).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(one, 2), HostValue.floats(one, 2),
                        HostValue.floats(one, 7), HostValue.floats(point, 3, 5)), values -> {
                    assertArrayEquals(new float[]{22}, values.getFirst().toFloatArray(), 0);
                    assertArrayEquals(new float[]{30}, values.getLast().toFloatArray(), 0);
                });
    }

    @Test void gradientUsesTheThreeDynamicQuantizationOutputsAtTheReplacementWidth() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var point = Shape.of(3);
        var graph = GraphProto.newBuilder().setName("replacement_quantization")
                .addInput(valueInfo("x", scalar))
                .addInput(valueInfo("values", type.descriptor(Shape.ofDimensions(new DynamicDimension("lanes")))))
                .addInput(valueInfo("point", type.descriptor(point)))
                .addNode(node("DynamicQuantizeLinear", "codes", "values").addOutput("scale").addOutput("zero"))
                .addNode(node("DequantizeLinear", "decoded", "codes", "scale", "zero"))
                .addNode(node("ReduceSum", "factor", "decoded").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("values"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(VECTOR, 0, 1), HostValue.floats(point, 0, 1, 3)),
                values -> {
                    assertArrayEquals(new float[]{2}, values.getFirst().toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{4}, values.getLast().toFloatArray(), 1e-6f);
                });
    }

    @Test void gradientUsesTheReplacementSpatialWidthForGlobalPoolingAndNormalization() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var point = Shape.of(1, 1, 3);
        var geometry = Shape.ofDimensions(point.dimension(0), point.dimension(1), new DynamicDimension("width"));
        var graph = GraphProto.newBuilder().setName("replacement_normalized_pooling")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("image", type.descriptor(geometry)))
                .addInput(valueInfo("point", type.descriptor(point)))
                .addNode(node("LpNormalization", "normalized", "image").addAttribute(integer("axis", -1)))
                .addNode(node("GlobalAveragePool", "pooled", "normalized"))
                .addNode(node("GlobalMaxPool", "maximum", "normalized"))
                .addNode(node("Mean", "overall", "pooled", "maximum"))
                .addNode(node("ReduceSum", "factor", "overall").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("image"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(Shape.of(1, 1, 2), 3, 4), HostValue.floats(point, 1, 2, 2)),
                values -> {
                    assertArrayEquals(new float[]{1.5f}, values.getFirst().toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{11f / 18}, values.getLast().toFloatArray(), 1e-6f);
                });
    }

    @Test void gradientUsesTheReplacementLengthAndScaleOfFlexAttentionWithoutModifiers() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var query = Shape.of(1, 1, 1, 1);
        var point = Shape.of(1, 1, 2, 1);
        var geometry = Shape.ofDimensions(query.dimension(0), query.dimension(1),
                new DynamicDimension("queries"), query.dimension(3));
        var graph = GraphProto.newBuilder().setName("replacement_flex_attention")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("q", type.descriptor(geometry)))
                .addInput(valueInfo("k", type.descriptor(point))).addInput(valueInfo("v", type.descriptor(point)))
                .addInput(valueInfo("new_q", type.descriptor(point)))
                .addNode(node("FlexAttention", "attended", "q", "k", "v").setDomain("ai.onnx.preview")
                        .addAttribute(AttributeProto.newBuilder().setName("scale").setType(AttributeType.FLOAT)
                                .setF((float) Math.log(3))))
                .addNode(node("ReduceSum", "factor", "attended").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("new_q").addInput("k").addInput("v")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("q")).addStrings(ByteString.copyFromUtf8("k"))
                                .addStrings(ByteString.copyFromUtf8("v"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)).addOpsetImport(opset("ai.onnx.preview", 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(query, 0), HostValue.floats(point, 0, 1),
                        HostValue.floats(point, 2, 6), HostValue.floats(point, 1, 0)), values -> {
                    assertArrayEquals(new float[]{8}, values.getFirst().toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{9}, values.getLast().toFloatArray(), 1e-6f);
                });
    }

    @Test void gradientRebindsLegacyTileAndSplitInsideADenseBranch() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var flags = OnnxTensor.BOOL.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("use_tiled_sum")
                .addInitializer(tensor("repeats", type, SCALAR).addFloatData(2))
                .addInitializer(tensor("axis", type, SCALAR).addFloatData(0))
                .addInitializer(tensor("weights", type, Shape.of(3)).addAllFloatData(List.of(1f, 5f, 7f)))
                .addInitializer(tensor("lengths", type, Shape.of(2)).addAllFloatData(List.of(1f, 2f)))
                .addNode(node("Tile", "tiled", "data", "repeats", "axis"))
                .addNode(node("Split", "head", "weights", "lengths").addOutput("tail"))
                .addNode(node("ReduceSum", "sum", "tiled").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "tail_sum", "tail").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "total", "sum", "tail_sum")).addOutput(valueInfo("total", scalar));
        var no = GraphProto.newBuilder().setName("use_original_sum")
                .addNode(node("ReduceSum", "simple", "data").addAttribute(integer("keepdims", 0)))
                .addOutput(valueInfo("simple", scalar));
        var graph = GraphProto.newBuilder().setName("legacy_geometry_at_replacement_point")
                .addInput(valueInfo("scale", scalar)).addInput(valueInfo("selected", flags))
                .addInput(valueInfo("data", type.descriptor(Shape.ofDimensions(new DynamicDimension("elements")))))
                .addInput(valueInfo("point", type.descriptor(Shape.of(2))))
                .addNode(node("If", "factor", "selected").addAttribute(region("then_branch", yes)).addAttribute(region("else_branch", no)))
                .addNode(node("Mul", "loss", "factor", "scale"))
                .addNode(gradient("dx", "loss", "scale", "scale").addInput("point").addInput("selected")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("data")).addStrings(ByteString.copyFromUtf8("selected"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).setOpsetImport(0, opset("", 1)).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.copyOf(flags, new byte[]{1}), HostValue.floats(Shape.of(1), 2),
                        HostValue.floats(Shape.of(2), 3, 5)), values -> {
                    assertArrayEquals(new float[]{96}, values.getFirst().toFloatArray(), 0f);
                    assertArrayEquals(new float[]{192}, values.getLast().toFloatArray(), 0f);
                });
    }

    @Test void gradientRebindsAFlexAttentionModifierWithSparseLocalWeights() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var query = Shape.of(1, 1, 1, 1);
        var replacement = Shape.of(1, 1, 2, 1);
        var length = new DynamicDimension("queries");
        var phase = type.descriptor(Shape.ofDimensions(query.dimension(0), query.dimension(1), length, replacement.dimension(2)));
        var probabilities = GraphProto.newBuilder().setName("probability")
                .addSparseInitializer(sparse("weights", List.of(4L), false, 2))
                .addInput(valueInfo("probs", phase))
                .addNode(node("ReduceSum", "total_weight", "weights").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "effective_gain", "gain", "total_weight"))
                .addNode(node("Mul", "scaled", "probs", "effective_gain"))
                .addOutput(valueInfo("scaled", phase));
        var graph = GraphProto.newBuilder().setName("rebind_attention_modifier")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("new_gain", scalar))
                .addInput(valueInfo("q", type.descriptor(Shape.ofDimensions(query.dimension(0), query.dimension(1), length, query.dimension(3)))))
                .addInput(valueInfo("new_q", type.descriptor(replacement)))
                .addInput(valueInfo("k", type.descriptor(replacement))).addInput(valueInfo("v", type.descriptor(replacement)))
                .addInitializer(tensor("gain", type, SCALAR).addFloatData(2))
                .addNode(node("FlexAttention", "attended", "q", "k", "v").setDomain("ai.onnx.preview")
                        .addAttribute(region("prob_mod", probabilities)))
                .addNode(node("ReduceSum", "factor", "attended").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient("dx", "loss", "x", "x").addInput("new_q").addInput("k").addInput("v").addInput("new_gain")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("q")).addStrings(ByteString.copyFromUtf8("k"))
                                .addStrings(ByteString.copyFromUtf8("v")).addStrings(ByteString.copyFromUtf8("gain"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).addOpsetImport(opset(TRAINING, 1)).addOpsetImport(opset("ai.onnx.preview", 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(SCALAR, 3), HostValue.floats(query, 0),
                        HostValue.floats(replacement, 0, 0), HostValue.floats(replacement, 0, 1),
                        HostValue.floats(replacement, 2, 6)), values -> {
                    assertArrayEquals(new float[]{32}, values.getFirst().toFloatArray(), 0f);
                    assertArrayEquals(new float[]{48}, values.getLast().toFloatArray(), 0f);
                });
    }

    @Test void gradientUsesTheReplacementCacheStartOfTensorScatter() throws Exception {
        var type = OnnxTensor.FLOAT32;
        var scalar = type.descriptor(SCALAR);
        var cache = Shape.of(1, 1, 3);
        var update = Shape.of(1, 1, 1);
        var starts = Shape.of(1);
        var graph = GraphProto.newBuilder().setName("replacement_cache_start")
                .addInput(valueInfo("scale", scalar))
                .addInput(valueInfo("cache", type.descriptor(cache)))
                .addInput(valueInfo("update", type.descriptor(update)))
                .addInput(valueInfo("point", OnnxTensor.INT64.descriptor(starts)))
                .addInitializer(tensor("start", OnnxTensor.INT64, starts).addInt64Data(0))
                .addNode(node("TensorScatter", "written", "cache", "update", "start").addAttribute(integer("axis", -1)))
                .addNode(node("ReduceSum", "total", "written").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "total", "scale"))
                .addNode(gradient("dx", "loss", "scale", "scale").addInput("cache").addInput("update").addInput("point")
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("cache")).addStrings(ByteString.copyFromUtf8("update"))
                                .addStrings(ByteString.copyFromUtf8("start"))))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        roundTrip(model(graph).setOpsetImport(0, opset("", 24)).addOpsetImport(opset(TRAINING, 1)),
                List.of(HostValue.floats(SCALAR, 2), HostValue.floats(cache, 1, 2, 4), HostValue.floats(update, 7),
                        HostValue.longs(starts, 1)), values -> {
                    assertArrayEquals(new float[]{26}, values.getFirst().toFloatArray(), 0f);
                    assertArrayEquals(new float[]{12}, values.getLast().toFloatArray(), 0f);
                });
    }

    private static NodeProto.Builder gradient(String result, String target, String original, String replacement) {
        return node("Gradient", result, replacement).setDomain(TRAINING)
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS).addStrings(ByteString.copyFromUtf8(original)))
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(target)));
    }

    @Test void flexAttentionModifiersCaptureOuterVariablesAtTheCorrectStage() throws Exception {
        var query = Shape.of(1, 2, 1, 1);
        var kv = Shape.of(1, 1, 2, 1);
        var scores = OnnxTensor.FLOAT32.descriptor(Shape.of(1, 2, 1, 2));
        var scoreMod = GraphProto.newBuilder().setName("score_mod").addInput(valueInfo("scores", scores))
                .addNode(node("Add", "shifted", "scores", "bias").setName("authored_score_shift")
                        .addDeviceConfigurations(NodeDeviceConfigurationProto.newBuilder().setConfigurationId("mesh").setPipelineStage(1)
                                .addShardingSpec(ShardingSpecProto.newBuilder().setTensorName("bias").addDevice(0))))
                .addOutput(valueInfo("shifted", scores));
        var probMod = GraphProto.newBuilder().setName("prob_mod").addInput(valueInfo("probs", scores))
                .setDocString("Apply a probability multiplier.")
                .addNode(node("Mul", "damped", "probs", "factor")).addOutput(valueInfo("damped", scores));
        var f32 = OnnxTensor.FLOAT32;
        var graph = GraphProto.newBuilder().setName("attention_with_captures")
                .addInput(valueInfo("q", f32.descriptor(query)))
                .addInput(valueInfo("k", f32.descriptor(kv)))
                .addInput(valueInfo("v", f32.descriptor(kv)))
                .addInput(valueInfo("bias", f32.descriptor(VECTOR)))
                .addInput(valueInfo("factor", f32.descriptor(SCALAR)))
                .addNode(node("FlexAttention", "y", "q", "k", "v").setDomain("ai.onnx.preview")
                        .addAttribute(region("score_mod", scoreMod)).addAttribute(region("prob_mod", probMod)))
                .addOutput(valueInfo("y", f32.descriptor(query)));
        roundTrip(model(graph).setIrVersion(11).addOpsetImport(opset("ai.onnx.preview", 1))
                        .addConfiguration(DeviceConfigurationProto.newBuilder().setName("mesh").setNumDevices(1)),
                List.of(HostValue.floats(query, 0, 0), HostValue.floats(kv, 0, 0), HostValue.floats(kv, 2, 6),
                        HostValue.floats(VECTOR, 0, (float) Math.log(3)), HostValue.floats(SCALAR, 0.5f)),
                values -> assertArrayEquals(new float[]{2.5f, 2.5f}, values.getFirst().toFloatArray(), 1e-6f));
        var exported = ModelProto.parseFrom(Files.readAllBytes(directory.resolve("exported.onnx")));
        var phases = exported.getGraph().getNodeList().stream().filter(n -> n.getOpType().equals("If"))
                .flatMap(n -> n.getAttributeList().stream()).filter(a -> a.getName().equals("then_branch"))
                .map(AttributeProto::getG).toList();
        var score = phases.stream().filter(g -> g.getName().equals("score_mod")).findFirst().orElseThrow();
        var shift = score.getNodeList().stream().filter(n -> n.getName().equals("authored_score_shift"))
                .findFirst().orElseThrow();
        var placement = shift.getDeviceConfigurations(0);
        assertEquals(1, placement.getPipelineStage());
        assertEquals("bias", placement.getShardingSpec(0).getTensorName());
        assertTrue(phases.stream().anyMatch(g -> g.getName().equals("prob_mod")
                && g.getDocString().equals("Apply a probability multiplier.")));
    }

    @Test void flexAttentionPreservesPlacementInsideScoreModifierIf() throws Exception {
        var f32 = OnnxTensor.FLOAT32;
        var query = Shape.of(1, 1, 1, 1);
        var kv = Shape.of(1, 1, 2, 1);
        var scores = f32.descriptor(Shape.of(1, 1, 1, 2));
        var condition = OnnxTensor.BOOL.descriptor(SCALAR);
        var thenBranch = GraphProto.newBuilder().setName("add_bias")
                .addNode(node("Add", "shifted_scores", "scores", "bias").setName("nested_score_shift")
                        .addDeviceConfigurations(NodeDeviceConfigurationProto.newBuilder().setConfigurationId("mesh")
                                .setPipelineStage(1).addShardingSpec(ShardingSpecProto.newBuilder()
                                        .setTensorName("bias").addDevice(0))))
                .addOutput(valueInfo("shifted_scores", scores));
        var elseBranch = GraphProto.newBuilder().setName("keep_scores")
                .addNode(node("Identity", "unchanged_scores", "scores").setName("nested_score_identity"))
                .addOutput(valueInfo("unchanged_scores", scores));
        var scoreMod = GraphProto.newBuilder().setName("score_mod")
                .addInput(valueInfo("scores", scores))
                .addNode(node("If", "selected_scores", "apply_bias")
                        .addAttribute(region("then_branch", thenBranch)).addAttribute(region("else_branch", elseBranch)))
                .addOutput(valueInfo("selected_scores", scores));
        var graph = GraphProto.newBuilder().setName("attention_with_nested_placement")
                .addInput(valueInfo("q", f32.descriptor(query)))
                .addInput(valueInfo("k", f32.descriptor(kv)))
                .addInput(valueInfo("v", f32.descriptor(kv)))
                .addInput(valueInfo("bias", f32.descriptor(VECTOR)))
                .addInput(valueInfo("apply_bias", condition))
                .addNode(node("FlexAttention", "y", "q", "k", "v").setDomain("ai.onnx.preview")
                        .addAttribute(region("score_mod", scoreMod)))
                .addOutput(valueInfo("y", f32.descriptor(query)));
        var q = HostValue.floats(query, 0);
        var k = HostValue.floats(kv, 0, 0);
        var v = HostValue.floats(kv, 2, 6);
        var bias = HostValue.floats(VECTOR, 0, (float) Math.log(3));
        roundTrip(model(graph).setIrVersion(11).addOpsetImport(opset("ai.onnx.preview", 1))
                        .addConfiguration(DeviceConfigurationProto.newBuilder().setName("mesh").setNumDevices(1)),
                List.of(
                        new InferenceExample(List.of(q, k, v, bias, HostValue.copyOf(condition, new byte[]{1})),
                                values -> assertArrayEquals(new float[]{5}, values.getFirst().toFloatArray(), 1e-6f)),
                        new InferenceExample(List.of(q, k, v, bias, HostValue.copyOf(condition, new byte[]{0})),
                                values -> assertArrayEquals(new float[]{4}, values.getFirst().toFloatArray(), 1e-6f))),
                true);

        var exported = ModelProto.parseFrom(Files.readAllBytes(directory.resolve("exported.onnx")));
        assertTrue(exported.getConfigurationList().stream()
                .anyMatch(config -> config.getName().equals("mesh") && config.getNumDevices() == 1));
        var branch = nodesInGraphTree(exported.getGraph()).filter(n -> n.getOpType().equals("If"))
                .filter(n -> n.getAttributeList().stream().anyMatch(a -> a.getName().equals("then_branch")
                        && a.getG().getNodeList().stream().anyMatch(child -> child.getName().equals("nested_score_shift"))))
                .findFirst().orElseThrow();
        var shift = branch.getAttributeList().stream().filter(a -> a.getName().equals("then_branch"))
                .flatMap(a -> a.getG().getNodeList().stream()).filter(n -> n.getName().equals("nested_score_shift"))
                .findFirst().orElseThrow();
        assertEquals("Add", shift.getOpType());
        assertEquals(1, shift.getDeviceConfigurationsCount());
        var placement = shift.getDeviceConfigurations(0);
        assertEquals("mesh", placement.getConfigurationId());
        assertEquals(1, placement.getPipelineStage());
        assertEquals(1, placement.getShardingSpecCount());
        var sharding = placement.getShardingSpec(0);
        assertEquals(List.of(0L), sharding.getDeviceList());
        assertEquals(exported.getGraph().getInput(3).getName(), shift.getInput(1));
        assertEquals(shift.getInput(1), sharding.getTensorName());
        var identity = branch.getAttributeList().stream().filter(a -> a.getName().equals("else_branch"))
                .flatMap(a -> a.getG().getNodeList().stream()).filter(n -> n.getName().equals("nested_score_identity"))
                .findFirst().orElseThrow();
        assertEquals("Identity", identity.getOpType());
        assertEquals(0, identity.getDeviceConfigurationsCount());
    }

    private static Stream<NodeProto> nodesInGraphTree(GraphProto graph) {
        return graph.getNodeList().stream().flatMap(node -> Stream.concat(Stream.of(node),
                node.getAttributeList().stream().filter(AttributeProto::hasG)
                        .flatMap(attribute -> nodesInGraphTree(attribute.getG()))));
    }

    private void roundTrip(ModelProto.Builder model, List<HostValue> inputs, Consumer<List<HostValue>> check) throws Exception {
        roundTrip(model, List.of(new InferenceExample(inputs, check)));
    }

    private record InferenceExample(List<HostValue> inputs, Consumer<List<HostValue>> check) {}

    private void roundTrip(ModelProto.Builder model, List<InferenceExample> examples) throws Exception {
        roundTrip(model, examples, false);
    }

    private void roundTrip(ModelProto.Builder model, List<InferenceExample> examples, boolean checkPortable) throws Exception {
        var source = directory.resolve("source.onnx");
        var artifact = directory.resolve("model.synmodel");
        var exported = directory.resolve("exported.onnx");
        Files.write(source, model.build().toByteArray());
        if (checkPortable) OnnxConformance.checkPortableRoundTrip(source, source);
        Artifacts.save(artifact, Onnx.read(source));
        var nativeModel = Artifacts.loadCurrent(artifact);
        Onnx.write(exported, nativeModel);
        if (checkPortable) OnnxConformance.checkPortableRoundTrip(source, exported);
        var variants = List.of(Map.entry("native artifact", nativeModel), Map.entry("ONNX reimport", Onnx.read(exported)));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var variant : variants) {
                    try (var session = Execution.on(runtime).load(variant.getValue()).polymorphic().compileInference()) {
                        for (var example : examples) example.check().accept(session.run(example.inputs()));
                    } catch (RuntimeException failure) {
                        throw new AssertionError(provider + " / " + variant.getKey(), failure);
                    }
                }
            }
        }
    }

    private static SparseTensorProto.Builder sparse(String name, List<Long> indices, boolean coordinates, float... values) {
        var data = tensor(name, OnnxTensor.FLOAT32, Shape.of(values.length));
        for (var value : values) data.addFloatData(value);
        var indexShape = coordinates ? Shape.of(values.length, 2) : Shape.of(values.length);
        return SparseTensorProto.newBuilder().addDims(2).addDims(3).setValues(data)
                .setIndices(tensor("", OnnxTensor.INT64, indexShape).addAllInt64Data(indices));
    }

    private static ModelProto.Builder model(GraphProto.Builder graph) {
        return ModelProto.newBuilder().setIrVersion(10).setGraph(graph).addOpsetImport(opset("", 17));
    }

    private static OperatorSetIdProto.Builder opset(String domain, int version) {
        return OperatorSetIdProto.newBuilder().setDomain(domain).setVersion(version);
    }

    private static HostValue number(double value) { return HostValue.doubles(SCALAR, value); }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder real(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOAT).setF(value);
    }

    private static AttributeProto.Builder region(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(graph);
    }
}
