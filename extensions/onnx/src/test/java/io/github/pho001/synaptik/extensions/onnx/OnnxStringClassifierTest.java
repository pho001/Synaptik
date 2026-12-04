package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.InferenceSession;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.FunctionProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxStringClassifierTest {
    private static final String FIRST = "猫\0é";
    private static final String SECOND = "🙂e\u0301";
    private static final String ML = "ai.onnx.ml";
    private static final HostValue INPUT = HostValue.floats(Shape.of(3, 1), -2, 0, 2);
    @TempDir Path directory;

    @Test void linearLabelsResolveInsideNestedLexicalFunctions() throws Exception {
        var linear = classifier("LinearClassifier", "features", "label", "score")
                .addAttribute(AttributeProto.newBuilder().setName("classlabels_strings").setType(AttributeType.STRINGS)
                        .setRefAttrName("labels"))
                .addAttribute(floats("coefficients", -1, 1, 0)).addAttribute(floats("intercepts", 0, 0, 1));
        var function = FunctionProto.newBuilder().setDomain("local").setName("Classify")
                .addOpsetImport(opset(ML, 1)).addInput("features").addOutput("label").addOutput("score")
                .addAttribute("labels").addNode(linear);
        var branch = GraphProto.newBuilder().setName("lexical").addNode(NodeProto.newBuilder()
                        .setDomain("local").setOpType("Classify").addInput("x").addOutput("y").addOutput("z")
                        .addAttribute(strings("labels", FIRST, SECOND, FIRST)))
                .addOutput(OnnxValueTypes.port("y", new ValueType.Text(Shape.of(3))))
                .addOutput(OnnxValueTypes.port("z", tensor(DataType.FLOAT32, 3, 3)));
        var graph = graph().addInput(OnnxValueTypes.port("cond", tensor(DataType.BOOL)))
                .addNode(NodeProto.newBuilder().setOpType("If").addInput("cond").addOutput("y").addOutput("z")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(branch))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(branch)));
        outputs(graph, "y", "z", 3);
        run(model(graph).addOpsetImport(opset("local", 1)).addFunctions(function),
                List.of(INPUT, HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.of()), new byte[]{1})),
                actual -> assertResult(actual, 0, List.of(FIRST, FIRST, SECOND), 3, 2, -2, 1, 0, 0, 1, -2, 2, 1));
    }

    @Test void gradientUsesTheStringLabelAtTheReplacementClassifierInput() throws Exception {
        var features = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("source_batch"), Shape.of(1).dimension(0))));
        var scalar = tensor(DataType.FLOAT32);
        var label = new ValueType.Text(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("classifier_gradient")
                .addInput(OnnxValueTypes.port("features", features))
                .addInput(OnnxValueTypes.port("replacement", tensor(DataType.FLOAT32, 2, 1)))
                .addInput(OnnxValueTypes.port("x", scalar))
                .addInput(OnnxValueTypes.port("tag", label))
                .addNode(classifier("LinearClassifier", "features", "label", "score")
                        .addAttribute(strings("classlabels_strings", FIRST, SECOND, "other"))
                        .addAttribute(floats("coefficients", -1, 1, 0)).addAttribute(floats("intercepts", 0, 0, 1)))
                .addNode(NodeProto.newBuilder().setOpType("Equal").addInput("label").addInput("tag").addOutput("matches"))
                .addNode(NodeProto.newBuilder().setOpType("Cast").addInput("matches").addOutput("factor")
                        .addAttribute(AttributeProto.newBuilder().setName("to").setType(AttributeType.INT).setI(1)))
                .addNode(NodeProto.newBuilder().setOpType("Mul").addInput("x").addInput("factor").addOutput("y"))
                .addNode(NodeProto.newBuilder().setDomain("ai.onnx.preview.training").setOpType("Gradient")
                        .addInput("x").addInput("replacement").addInput("tag").addOutput("dx")
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("y")))
                        .addAttribute(strings("xs", "x")).addAttribute(strings("zs", "features", "tag")))
                .addOutput(OnnxValueTypes.port("dx", tensor(DataType.FLOAT32, 2)));
        var source = directory.resolve("classifier_gradient.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph).addOpsetImport(opset("", 19))
                .addOpsetImport(opset(ML, 1)).addOpsetImport(opset("ai.onnx.preview.training", 1)).build().toByteArray());
        var snapshot = directory.resolve("classifier_gradient.synmodel");
        Artifacts.save(snapshot, Onnx.read(source));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(Artifacts.loadCurrent(snapshot)).polymorphic().compileInference()) {
                var match = StringTensorValue.of(Shape.of(2), List.of(SECOND, SECOND));
                for (float replacement : new float[]{2, -2}) {
                    var result = session.runValues(List.of(HostValue.floats(Shape.of(1, 1), -2),
                            HostValue.floats(Shape.of(2, 1), replacement, -replacement), HostValue.floats(Shape.of(), 3), match));
                    var expected = replacement > 0 ? new float[]{1, 0} : new float[]{0, 1};
                    assertArrayEquals(expected, ((HostValue) result.getFirst()).toFloatArray());
                }
            }
        }
    }

    @Test void singleLinearLabelHasEmptyFallback() throws Exception {
        var graph = outputs(graph().addNode(classifier("LinearClassifier", "x", "y", "z")
                .addAttribute(strings("classlabels_strings", FIRST))
                .addAttribute(floats("coefficients", 1)).addAttribute(floats("intercepts", 0))), "y", "z", 1);
        run(model(graph).addOpsetImport(opset(ML, 1)), List.of(INPUT),
                actual -> assertResult(actual, 0, List.of("", FIRST, FIRST), 1, -2, 0, 2));
    }

    @Test void symbolicBinaryWidthSelectsOrdinalsBeforeMappingExactStringLabels() throws Exception {
        var batch = new DynamicDimension("examples");
        var size = Shape.ofDimensions(batch, new DynamicDimension("features"));
        var graph = GraphProto.newBuilder().setName("symbolic_string_classifier")
                .addInput(OnnxValueTypes.port("x", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT64, size))))
                .addNode(classifier("LinearClassifier", "x", "y", "z")
                        .addAttribute(strings("classlabels_strings", FIRST, SECOND))
                        .addAttribute(floats("coefficients", 1, 0, 1, .5f)))
                .addOutput(OnnxValueTypes.port("y", new ValueType.Text(Shape.ofDimensions(batch))))
                .addOutput(OnnxValueTypes.port("z", new ValueType.Tensor(
                        new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(batch, new StaticDimension(2))))));
        withRoundTrip(model(graph).addOpsetImport(opset(ML, 1)), true, session -> {
            assertResult(session.runValues(List.of(HostValue.doubles(Shape.of(1, 2), 16777216, 1))),
                    0, List.of(SECOND), 2, 16777216, 16777216);
            assertResult(session.runValues(List.of(HostValue.doubles(Shape.of(2, 4), 1, 7, 2, 6, -4, 7, 1, 0))),
                    0, List.of(SECOND, FIRST), 2, -6, 6, 3, -3);
            assertResult(session.runValues(List.of(HostValue.doubles(Shape.of(0, 2)))), 0, List.of(), 2);
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(HostValue.doubles(Shape.of(0, 3)))));
        });
    }

    @Test void svmStringLabelsUseVotesInsteadOfNumericPositiveWeightOverride() throws Exception {
        var binary = svm("binary", "margins", FIRST, SECOND).addAttribute(floats("coefficients", 1, 1))
                .addAttribute(floats("support_vectors", 1, 0)).addAttribute(ints("vectors_per_class", 1, 1));
        var complementary = binary.clone().setOutput(0, "complementary").setOutput(1, "complementaryScores")
                .addAttribute(AttributeProto.newBuilder().setName("post_transform").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("SOFTMAX")));
        var single = svm("sole", "singleScore", FIRST).addAttribute(floats("coefficients", 1));
        var graph = outputs(graph().addNode(binary), "binary", "margins", 2);
        outputs(graph.addNode(complementary), "complementary", "complementaryScores", 2);
        outputs(graph.addNode(single), "sole", "singleScore", 1);
        run(model(graph).addOpsetImport(opset(ML, 1)), List.of(INPUT), actual -> {
            assertResult(actual, 0, List.of(SECOND, SECOND, FIRST), 2, 2, -2, 0, 0, -2, 2);
            assertResult(actual, 2, List.of(SECOND, SECOND, FIRST), 2, 3, -2, 1, 0, -1, 2);
            assertResult(actual, 4, List.of(FIRST, FIRST, FIRST), 1, -2, 0, 2);
        });
    }

    @Test void historicalTreeStringLabelsPreserveBinaryScoresAndTies() throws Exception {
        var tree = classifier("TreeEnsembleClassifier", "x", "y", "z")
                .addAttribute(strings("classlabels_strings", FIRST, SECOND))
                .addAttribute(ints("nodes_treeids", 0, 0, 0)).addAttribute(ints("nodes_nodeids", 0, 1, 2))
                .addAttribute(ints("nodes_featureids", 0, 0, 0)).addAttribute(floats("nodes_values", 0, 0, 0))
                .addAttribute(strings("nodes_modes", "BRANCH_LEQ", "LEAF", "LEAF"))
                .addAttribute(ints("nodes_truenodeids", 1, 0, 0)).addAttribute(ints("nodes_falsenodeids", 2, 0, 0))
                .addAttribute(ints("class_ids", 0, 0)).addAttribute(ints("class_treeids", 0, 0))
                .addAttribute(ints("class_nodeids", 1, 2)).addAttribute(floats("class_weights", .5f, .75f));
        var graph = outputs(graph().addNode(tree), "y", "z", 2);
        run(model(graph).addOpsetImport(opset(ML, 4)), List.of(INPUT), actual ->
                assertResult(actual, 0, List.of(FIRST, FIRST, SECOND), 2, .5f, .5f, .5f, .5f, .25f, .75f));
    }

    @Test void unaryTreeKeepsItsOnlyStringLabelAcrossDifferentScores() throws Exception {
        var tree = classifier("TreeEnsembleClassifier", "x", "y", "z")
                .addAttribute(strings("classlabels_strings", FIRST))
                .addAttribute(ints("nodes_treeids", 0, 0, 0)).addAttribute(ints("nodes_nodeids", 0, 1, 2))
                .addAttribute(ints("nodes_featureids", 0, 0, 0)).addAttribute(floats("nodes_values", 0, 0, 0))
                .addAttribute(strings("nodes_modes", "BRANCH_LT", "LEAF", "LEAF"))
                .addAttribute(ints("nodes_truenodeids", 1, 0, 0)).addAttribute(ints("nodes_falsenodeids", 2, 0, 0))
                .addAttribute(ints("class_ids", 0, 0)).addAttribute(ints("class_treeids", 0, 0))
                .addAttribute(ints("class_nodeids", 1, 2)).addAttribute(floats("class_weights", -.25f, .75f));
        var graph = outputs(graph().addNode(tree), "y", "z", 1);
        run(model(graph).addOpsetImport(opset(ML, 3)), List.of(INPUT),
                actual -> assertResult(actual, 0, List.of(FIRST, FIRST, FIRST), 1, -.25f, .75f, .75f));
    }

    private void run(ModelProto.Builder model, List<Value> inputs, Consumer<List<Value>> inspect) throws Exception {
        withRoundTrip(model, false, session -> inspect.accept(session.runValues(inputs)));
    }

    private void withRoundTrip(ModelProto.Builder model, boolean polymorphic, Consumer<InferenceSession> inspect) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, model.build().toByteArray());
        var snapshot = directory.resolve("classifier.synmodel");
        Artifacts.save(snapshot, Onnx.read(source));
        var imported = Artifacts.loadCurrent(snapshot);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, imported, Onnx.WeightStorage.EMBEDDED);
        var reimported = Onnx.read(exported);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : List.of(imported, reimported)) {
                    var builder = Execution.on(runtime).load(artifact);
                    try (var session = (polymorphic ? builder.polymorphic() : builder).compileInference()) {
                        inspect.accept(session);
                    }
                }
            }
        }
    }

    private static void assertResult(List<Value> result, int at, List<String> labels, int classes, float... scores) {
        var text = (StringTensorValue) result.get(at);
        assertEquals(Shape.of(labels.size()), text.shape());
        assertEquals(labels, text.strings());
        var numeric = (HostValue) result.get(at + 1);
        assertEquals(Shape.of(labels.size(), classes), numeric.descriptor().shape());
        assertArrayEquals(scores, numeric.toFloatArray(), 0f);
    }

    private static GraphProto.Builder graph() {
        return GraphProto.newBuilder().setName("classifier").addInput(OnnxValueTypes.port("x", tensor(DataType.FLOAT32, 3, 1)));
    }

    private static GraphProto.Builder outputs(GraphProto.Builder graph, String label, String score, int classes) {
        return graph.addOutput(OnnxValueTypes.port(label, new ValueType.Text(Shape.of(3))))
                .addOutput(OnnxValueTypes.port(score, tensor(DataType.FLOAT32, 3, classes)));
    }

    private static ValueType.Tensor tensor(DataType type, long... shape) {
        return new ValueType.Tensor(new TensorDescriptor(type, Shape.of(shape)));
    }

    private static ModelProto.Builder model(GraphProto.Builder graph) {
        return ModelProto.newBuilder().setIrVersion(9).setGraph(graph).addOpsetImport(opset("", 18));
    }

    private static OperatorSetIdProto.Builder opset(String domain, long version) {
        return OperatorSetIdProto.newBuilder().setDomain(domain).setVersion(version);
    }

    private static NodeProto.Builder classifier(String kind, String input, String label, String score) {
        return NodeProto.newBuilder().setDomain(ML).setOpType(kind).addInput(input).addOutput(label).addOutput(score);
    }

    private static NodeProto.Builder svm(String label, String score, String... labels) {
        return classifier("SVMClassifier", "x", label, score).addAttribute(strings("classlabels_strings", labels))
                .addAttribute(floats("rho", 0));
    }

    private static AttributeProto.Builder strings(String name, String... values) {
        var attr = AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS);
        for (String value : values) attr.addStrings(ByteString.copyFromUtf8(value));
        return attr;
    }

    private static AttributeProto.Builder floats(String name, float... values) {
        var attr = AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOATS);
        for (float value : values) attr.addFloats(value);
        return attr;
    }

    private static AttributeProto.Builder ints(String name, long... values) {
        var attr = AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS);
        for (long value : values) attr.addInts(value);
        return attr;
    }
}
