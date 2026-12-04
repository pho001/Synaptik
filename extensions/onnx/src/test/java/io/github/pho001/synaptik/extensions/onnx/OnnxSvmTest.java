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
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxSvmTest {
    @TempDir Path directory;

    @Test void regressorsUseSupportKernelsAndStrictOneClassBoundary() throws Exception {
        var graph = GraphProto.newBuilder().setName("svm-regressors").addInput(port("x", OnnxTensor.FLOAT32, -1, 2));
        graph.addNode(regressor("linear", .25f, .5f, -.25f)).addOutput(port("linear", OnnxTensor.FLOAT32, -1, 1));
        graph.addNode(regressor("one_class", 0, .5f, -.25f).addAttribute(integer("one_class", 1)))
                .addOutput(port("one_class", OnnxTensor.FLOAT32, -1, 1));
        for (String kernel : List.of("LINEAR", "POLY", "RBF", "SIGMOID")) {
            graph.addNode(regressor(kernel, .25f, 2, -.5f)
                            .addAttribute(integer("n_supports", 2))
                            .addAttribute(floats("support_vectors", 1, 0, -1, 1))
                            .addAttribute(text("kernel_type", kernel))
                            .addAttribute(floats("kernel_params", .5f, .25f, 3)))
                    .addOutput(port(kernel, OnnxTensor.FLOAT32, -1, 1));
        }
        graph.addNode(regressor("transformed", .25f, .5f, -.25f).addAttribute(text("post_transform", "LOGISTIC")))
                .addOutput(port("transformed", OnnxTensor.FLOAT32, -1, 1));
        runRoundTrip(graph, HostValue.floats(Shape.of(3, 2), 0, 0, 1, -1, -1, 2), results -> {
            // The kernel rows come from evaluating the two support vectors [1,0] and [-1,1],
            // applying coefficients [2,-.5], and then adding rho .25.
            float[][] expected = {{.25f, 1, -.75f}, {-1, 1, -1}, {.25f, 3.25f, -3.25f},
                    {.2734375f, 1.3046875f, -2.4609375f}, {1.2791216f, 1.4539035f, -.01663405f},
                    {.6173780f, 1.8378724f, -.7105251f}, {.5621765f, .7310586f, .3208213f}};
            for (int i = 0; i < expected.length; i++) assertArrayEquals(expected[i], results.get(i).toFloatArray(), 1e-5f);
        });
    }

    @Test void linearClassifierUsesUntransformedScoresForBinaryDecisions() throws Exception {
        var graph = GraphProto.newBuilder().setName("svm-linear-classifier").addInput(port("x", OnnxTensor.FLOAT64, 2));
        addClassifier(graph, classifier("binary", .625f, 0, 0, .125f)
                .addAttribute(floats("rho", 0)).addAttribute(ints("classlabels_ints", 9, -17))
                .addAttribute(text("post_transform", "SOFTMAX")), "binary", 1, 2);
        addClassifier(graph, classifier("unary", -.625f, .25f)
                .addAttribute(floats("rho", .125f)).addAttribute(ints("classlabels_ints", -27)), "unary", 1, 1);
        runRoundTrip(graph, HostValue.doubles(Shape.of(2), 1, 2), results -> {
            // The all-positive binary rule selects the second label despite the first score being largest.
            assertArrayEquals(new long[]{-17}, results.get(0).toLongArray());
            assertArrayEquals(new float[]{.5926666f, .4073334f}, results.get(1).toFloatArray(), 1e-5f);
            assertArrayEquals(new long[]{-27}, results.get(2).toLongArray());
            assertArrayEquals(new float[]{0}, results.get(3).toFloatArray(), 1e-5f);
        });
    }

    @Test void unaryClassifierKeepsTheOnlyLabelAndOneLegacyScore() throws Exception {
        var graph = GraphProto.newBuilder().setName("svm-unary-classifier").addInput(port("x", OnnxTensor.FLOAT32, 3, 1));
        long label = (1L << 54) + 1;
        var transforms = List.of("NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT");
        for (var transform : transforms) {
            addClassifier(graph, classifier(transform, 1).addAttribute(floats("rho", 0))
                    .addAttribute(ints("classlabels_ints", label)).addAttribute(ints("vectors_per_class", 0))
                    .addAttribute(text("post_transform", transform)), transform, 3, 1);
        }
        runRoundTrip(graph, HostValue.floats(Shape.of(3, 1), 0, .5f, 1), results -> {
            for (int i = 0; i < transforms.size(); i++) {
                assertArrayEquals(new long[]{label, label, label}, results.get(2 * i).toLongArray());
                assertArrayEquals(i < 4 ? new float[]{0, .5f, 1}
                        : new float[]{Float.NEGATIVE_INFINITY, 0, Float.POSITIVE_INFINITY},
                        results.get(2 * i + 1).toFloatArray(), 1e-6f);
            }
        });
    }

    @Test void binarySvcKeepsVoteOrderSeparateFromTransformedMarginColumns() throws Exception {
        var graph = GraphProto.newBuilder().setName("svm-binary-svc").addInput(port("x", OnnxTensor.INT32, -1, 2));
        addClassifier(graph, binarySvc("logistic", 1, 0).addAttribute(text("post_transform", "LOGISTIC")), "logistic", -1, 2);
        addClassifier(graph, binarySvc("probit", .125f, .65f).addAttribute(text("post_transform", "PROBIT")), "probit", -1, 1);
        runRoundTrip(graph, HostValue.ints(Shape.of(3, 2), 0, 1, -2, 1, 1, 1), results -> {
            assertArrayEquals(new long[]{55, 55, 44}, results.get(0).toLongArray());
            assertArrayEquals(new float[]{.5f, .5f, .9820138f, .01798621f, .11920292f, .88079708f},
                    results.get(1).toFloatArray(), 1e-5f);
            assertArrayEquals(new long[]{44, 44, 44}, results.get(2).toLongArray());
            assertArrayEquals(new float[]{.38534f, -1.0366133f, 1.2817129f}, results.get(3).toFloatArray(), 1e-5f);
        });
    }

    @Test void multiclassSvcReturnsPairwiseMarginsOrCoupledProbabilities() throws Exception {
        var graph = GraphProto.newBuilder().setName("svm-multiclass-svc").addInput(port("x", OnnxTensor.FLOAT32, -1, 2));
        addClassifier(graph, multiclassSvc("raw"), "raw", -1, 3);
        addClassifier(graph, multiclassSvc("platt").addAttribute(floats("prob_a", -1, .5f, -2))
                .addAttribute(floats("prob_b", .75f, -.25f, .25f)), "platt", -1, 3);
        addClassifier(graph, classifier("four", 1, -1, 2, -.5f, 3, -2)
                .addAttribute(ints("classlabels_ints", 10, 20, 30, 40))
                .addAttribute(ints("vectors_per_class", 1, 0, 0, 1)).addAttribute(floats("support_vectors", 1, 0, 0, 1))
                .addAttribute(floats("rho", 0, 1, -1, 2, -2, 3)), "four", -1, 6);
        runRoundTrip(graph, HostValue.floats(Shape.of(3, 2), 0, 0, -2, -1, -2, 0), results -> {
            // First row ties all three votes; selection is by the first class, not the largest margin.
            long[] labels = {9_007_199_254_740_993L, -17, 42};
            assertArrayEquals(labels, results.get(0).toLongArray());
            assertArrayEquals(new float[]{.25f, -.75f, .125f, -1.25f, -3.25f, .875f, -2.75f, -1.75f, -1.875f},
                    results.get(1).toFloatArray(), 1e-5f);
            // The first row's largest probability is for class 1, but the label still comes from voting.
            assertArrayEquals(labels, results.get(2).toLongArray());
            // Independent scalar implementation of libsvm multiclass_probability (Wu–Lin–Weng method 2).
            assertArrayEquals(new float[]{.32942717f, .39653693f, .27403590f, .12762248f, .77450534f, .09787218f,
                    .30012517f, .23231584f, .46755899f}, results.get(3).toFloatArray(), 1e-5f);
            assertArrayEquals(new long[]{20, 20, 20}, results.get(4).toLongArray());
            assertArrayEquals(new float[]{0, 1, -1, 2, -2, 3, -2, -3, -6, 2, -1.5f, 5, -2, -3, -7, 2, -2, 3},
                    results.get(5).toFloatArray(), 1e-5f);
        });
    }

    @Test void rejectsInvalidModels() {
        var x = List.of(Tensor.input(DataType.FLOAT32, Shape.of(3, 2)));
        var mixed = classifier("mixed", 1, 2).addAttribute(floats("rho", 0)).addAttribute(ints("classlabels_ints", 1))
                .addAttribute(attribute("classlabels_strings", AttributeType.STRINGS).addStrings(ByteString.copyFromUtf8("one")));
        var error = assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(mixed.build(), x, 1, null));
        assertTrue(error.getMessage().contains("both integer and string labels"));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(binarySvc("prob", 1, 0)
                .addAttribute(floats("prob_a", 1)).build(), x, 2, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(multiclassSvc("counts")
                .clearAttribute().addAttribute(ints("classlabels_ints", 1, 2, 3)).addAttribute(ints("vectors_per_class", 2, -1, 1))
                .addAttribute(floats("support_vectors", 1, 1, 2, 2)).build(), x, 3, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(regressor("width", 0, 1).build(), x, 4, null));
        assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(regressor("params", 0, 1, 2)
                .addAttribute(text("kernel_type", "RBF")).addAttribute(floats("kernel_params", .5f, 0)).build(), x, 5, null));
    }

    @Test void oneLabelSupportVectorClassifierHasNoPairwiseDecision() {
        var x = List.of(Tensor.input(DataType.FLOAT32, Shape.of(3, 2)));
        // One declared class produces C*(C-1)/2 = 0 margins. The kernel voting model
        // cannot define a classifier score/decision here; do not substitute novelty-regression semantics.
        var unarySvc = classifier("unarySvc", 1).addAttribute(ints("classlabels_ints", 1))
                .addAttribute(ints("vectors_per_class", 1)).addAttribute(floats("support_vectors", 1, 2))
                .addAttribute(floats("rho", 0));
        var noPairs = assertThrows(IllegalArgumentException.class, () -> OnnxMl.read(unarySvc.build(), x, 1, null));
        assertTrue(noPairs.getMessage().contains("at least two classes"));
        assertTrue(noPairs.getMessage().contains("SVMRegressor"));
    }

    private void runRoundTrip(GraphProto.Builder graph, HostValue input, Consumer<List<HostValue>> verify) throws Exception {
        Path source = directory.resolve(graph.getName() + ".onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(1)).build().toByteArray());
        var lowered = Onnx.read(source);
        Path exported = directory.resolve(graph.getName() + "-standard.onnx");
        Onnx.write(exported, lowered);
        var standard = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(standard.getGraph().getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        var reimported = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(lowered, reimported)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        verify.accept(session.run(List.of(input)));
                    }
                }
            }
        }
    }

    private static void addClassifier(GraphProto.Builder graph, NodeProto.Builder node, String name, int batch, int width) {
        graph.addNode(node).addOutput(port(name, OnnxTensor.INT64, batch))
                .addOutput(port(name + "_scores", OnnxTensor.FLOAT32, batch, width));
    }

    private static NodeProto.Builder regressor(String name, float bias, float... coefficients) {
        return ml("SVMRegressor", name).addAttribute(floats("coefficients", coefficients)).addAttribute(floats("rho", bias));
    }

    private static NodeProto.Builder classifier(String name, float... coefficients) {
        return ml("SVMClassifier", name, name + "_scores").addAttribute(floats("coefficients", coefficients));
    }

    private static NodeProto.Builder binarySvc(String name, float coefficient, float bias) {
        return classifier(name, coefficient, -coefficient).addAttribute(ints("classlabels_ints", 44, 55))
                .addAttribute(ints("vectors_per_class", 1, 1)).addAttribute(floats("support_vectors", 1, 0, -1, 0))
                .addAttribute(floats("rho", bias));
    }

    private static NodeProto.Builder multiclassSvc(String name) {
        return classifier(name, 1, -2, .5f, 1.5f, 2, .25f, -1, -2)
                .addAttribute(ints("classlabels_ints", 9_007_199_254_740_993L, -17, 42))
                .addAttribute(ints("vectors_per_class", 1, 2, 1)).addAttribute(floats("support_vectors", 1, 0, 0, 1, 1, 1, -1, 1))
                .addAttribute(floats("rho", .25f, -.75f, .125f));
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

    private static NodeProto.Builder ml(String kind, String... outputs) {
        return NodeProto.newBuilder().setDomain("ai.onnx.ml").setOpType(kind).addInput("x").addAllOutput(List.of(outputs));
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
}
