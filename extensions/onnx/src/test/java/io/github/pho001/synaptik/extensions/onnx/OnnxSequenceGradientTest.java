package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxSequenceGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT64;
    private static final Shape SCALAR = Shape.scalar();
    @TempDir Path directory;

    @Test void routesRepeatedMembersAndDropsAnErasedTensorFromAHeterogeneousSequence() throws Exception {
        var two = Shape.of(2);
        var three = Shape.of(3);
        var one = Shape.of(1);
        var graph = GraphProto.newBuilder().setName("edited_sequence_gradient")
                .addInput(number("x", two)).addInput(number("erased", three)).addInput(number("survivor", one))
                .addInput(number("x_eval", two)).addInput(number("erased_eval", three))
                .addInitializer(tensor("zero", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addInitializer(tensor("minus_one", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addInitializer(tensor("minus_two", OnnxTensor.INT64, SCALAR).addInt64Data(-2))
                .addInitializer(tensor("minus_three", OnnxTensor.INT64, SCALAR).addInt64Data(-3))
                .addInitializer(tensor("minus_four", OnnxTensor.INT64, SCALAR).addInt64Data(-4))
                .addNode(node("SequenceConstruct", "initial", "x", "erased", "survivor"))
                .addNode(node("SequenceAt", "direct", "initial", "zero"))
                .addNode(node("SequenceInsert", "inserted", "initial", "x", "minus_one"))
                .addNode(node("SequenceInsert", "appended", "inserted", "x", ""))
                .addNode(node("SequenceErase", "shorter", "appended", "minus_four"))
                .addNode(node("SequenceErase", "edited", "shorter"))
                .addNode(node("Optional", "wrapped", "edited"))
                .addNode(node("OptionalGetElement", "unwrapped", "wrapped"))
                .addNode(node("SequenceAt", "first", "unwrapped", "minus_three"))
                .addNode(node("SequenceAt", "second", "unwrapped", "minus_two"))
                .addNode(node("Mul", "square", "first", "second"))
                .addNode(node("Add", "weighted", "square", "direct"))
                .addNode(sum("selection", "weighted"))
                .addNode(node("ConcatFromSequence", "joined", "unwrapped").addAttribute(integer("axis", 0)))
                .addNode(sum("concatenation", "joined"))
                .addNode(node("Add", "target", "selection", "concatenation"))
                .addNode(gradient("target", List.of("x", "erased"), List.of("survivor"), List.of("dx", "derased"),
                        "x_eval", "erased_eval", "survivor"))
                .addOutput(number("dx", two)).addOutput(number("derased", three));
        bothCpus(graph, List.of(HostValue.doubles(two, 9, 8), HostValue.doubles(three, 10, 20, 30), HostValue.doubles(one, 7),
                        HostValue.doubles(two, 2, -4), HostValue.doubles(three, 4, 5, 6)),
                new double[]{7, -5}, new double[]{0, 0, 0});
    }

    @Test void routesRuntimeEditsAcrossRanksWithoutPullingBackAnUnselectedSingularity() throws Exception {
        var vector = Shape.of(2);
        var matrix = Shape.of(2, 2);
        var positions = List.of("insert", "erase", "pick");
        var graph = GraphProto.newBuilder().setName("runtime_edited_ragged_gradient")
                .addInput(number("x", vector)).addInput(number("y", matrix))
                .addInput(number("x_eval", vector)).addInput(number("y_eval", matrix)).addInput(number("x_alt", vector))
                .addInput(index("insert", SCALAR)).addInput(index("erase", SCALAR)).addInput(index("pick", Shape.unranked()))
                .addInput(index("insert_eval", SCALAR)).addInput(index("erase_eval", SCALAR)).addInput(index("pick_eval", Shape.unranked()))
                .addInput(index("insert_alt", SCALAR)).addInput(index("erase_alt", SCALAR)).addInput(index("pick_alt", Shape.unranked()))
                .addNode(node("Sqrt", "singular", "x"))
                .addNode(node("SequenceEmpty", "empty").addAttribute(integer("dtype", FLOAT.number)))
                .addNode(node("SequenceInsert", "one", "empty", "y"))
                .addNode(node("SequenceInsert", "original", "one", "singular"))
                .addNode(node("SequenceInsert", "inserted", "original", "x", "insert"))
                .addNode(node("SequenceErase", "edited", "inserted", "erase"))
                .addNode(node("SequenceAt", "selected", "edited", "pick"))
                .addNode(node("Mul", "square", "selected", "selected"))
                .addNode(sum("target", "square"))
                .addNode(gradient("target", List.of("x", "y"), positions, List.of("dx", "dy"),
                        "x_eval", "y_eval", "insert_eval", "erase_eval", "pick_eval"))
                .addNode(gradient("target", List.of("x", "y"), positions, List.of("dx_alt", "dy_alt"),
                        "x_alt", "y", "insert_alt", "erase_alt", "pick_alt"))
                .addOutput(number("dx", vector)).addOutput(number("dy", matrix))
                .addOutput(number("dx_alt", vector)).addOutput(number("dy_alt", matrix));
        var model = reopen(graph);
        var target = directory.resolve("exported.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(target, model));
        assertTrue(refusal.getMessage().contains("input 'pick' (INT64) requires a declared rank"), refusal::getMessage);
        assertFalse(Files.exists(target));
        verifyOnBothCpus(List.of(model),
                at(raggedPoint(-2, 1, HostValue.longs(Shape.of(1), 0)),
                        new double[]{0, 0}, new double[]{2, -4, 6, -8}, new double[]{0, 6}, new double[]{0, 0, 0, 0}),
                invalid(raggedPoint(3, 1, HostValue.longs(Shape.of(1), 0)), "SequenceInsert position is out of bounds"),
                invalid(raggedPoint(-2, -4, HostValue.longs(Shape.of(1), 0)), "SequenceErase position is out of bounds"),
                invalid(raggedPoint(-2, 1, HostValue.longs(Shape.of(1), -3)), "SequenceAt position is out of bounds"),
                invalid(raggedPoint(-2, 1, HostValue.longs(Shape.of(0))), "requires an integer scalar or one-element vector"));
    }

    private static List<Value> raggedPoint(long insert, long erase, HostValue pick) {
        var two = Shape.of(2);
        var matrix = Shape.of(2, 2);
        var one = Shape.of(1);
        return List.of(HostValue.doubles(two, 9, 4), HostValue.doubles(matrix, 2, 3, 4, 5),
                HostValue.doubles(two, 0, 5), HostValue.doubles(matrix, 1, -2, 3, -4), HostValue.doubles(two, 0, 3),
                HostValue.longs(SCALAR, -1), HostValue.longs(SCALAR, -1), HostValue.longs(one, 0),
                HostValue.longs(SCALAR, 0), HostValue.longs(SCALAR, -1), HostValue.longs(one, -1),
                HostValue.longs(SCALAR, insert), HostValue.longs(SCALAR, erase), pick);
    }

    @Test void lazyNativeAliasesKeepAnIntermediateCutIndependentOfAnUnselectedPullback() throws Exception {
        var select = OnnxTensor.BOOL.descriptor(Shape.of(1));
        var squareRoot = GraphProto.newBuilder().setName("square_root").setDocString("A named lexical region.")
                .addNode(node("Sqrt", "root", "x")).addOutput(number("root", SCALAR));
        var negative = GraphProto.newBuilder().setName("negative")
                .addNode(node("Neg", "minus", "x")).addOutput(number("minus", SCALAR));
        var graph = GraphProto.newBuilder().setName("lazy_alias_cut")
                .addInput(number("x", SCALAR)).addInput(number("original", SCALAR))
                .addInput(number("x_eval", SCALAR)).addInput(number("point", SCALAR))
                .addInput(index("pick", SCALAR)).addInput(index("pick_eval", SCALAR))
                .addInput(valueInfo("choose", select))
                .addNode(node("If", "singular", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(squareRoot))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(negative)))
                .addNode(node("Identity", "alias", "singular"))
                .addNode(node("Identity", "cut", "original"))
                .addNode(node("SequenceConstruct", "members", "alias", "cut"))
                .addNode(node("SequenceAt", "selected", "members", "pick"))
                .addNode(node("Mul", "target", "selected", "selected"))
                .addNode(gradient("target", List.of("x", "cut"), List.of("pick", "choose"), List.of("dx", "dcut"),
                        "x_eval", "point", "pick_eval", "choose"))
                .addOutput(number("dx", SCALAR)).addOutput(number("dcut", SCALAR));
        bothCpusAt(graph,
                at(List.of(HostValue.doubles(SCALAR, 9), HostValue.doubles(SCALAR, 91),
                                HostValue.doubles(SCALAR, 0), HostValue.doubles(SCALAR, 3),
                                HostValue.longs(SCALAR, 0), HostValue.longs(SCALAR, -1), HostValue.copyOf(select, new byte[]{1})),
                        new double[]{0}, new double[]{6}),
                at(List.of(HostValue.doubles(SCALAR, 9), HostValue.doubles(SCALAR, 91),
                                HostValue.doubles(SCALAR, 4), HostValue.doubles(SCALAR, 3),
                                HostValue.longs(SCALAR, -1), HostValue.longs(SCALAR, 0), HostValue.copyOf(select, new byte[]{1})),
                        new double[]{1}, new double[]{0}),
                at(List.of(HostValue.doubles(SCALAR, 9), HostValue.doubles(SCALAR, 91),
                                HostValue.doubles(SCALAR, 4), HostValue.doubles(SCALAR, 3),
                                HostValue.longs(SCALAR, -1), HostValue.longs(SCALAR, 0), HostValue.copyOf(select, new byte[]{0})),
                        new double[]{8}, new double[]{0}));
    }

    @Test void stacksAlongANegativeNewAxisBeforeDifferentiating() throws Exception {
        var two = Shape.of(2);
        var graph = GraphProto.newBuilder().setName("stacked_sequence_gradient")
                .addInput(number("x", two)).addInput(number("x_eval", two)).addInput(number("fixed", two))
                .addInitializer(tensor("first", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addInitializer(tensor("weights", FLOAT, Shape.of(2, 2)).addAllDoubleData(List.of(11d, 2d, 7d, 3d)))
                .addNode(node("SequenceEmpty", "empty").addAttribute(integer("dtype", FLOAT.number)))
                .addNode(node("SequenceInsert", "one", "empty", "x"))
                .addNode(node("SequenceInsert", "pair", "one", "fixed", "first"))
                .addNode(node("ConcatFromSequence", "stack", "pair")
                        .addAttribute(integer("axis", -1)).addAttribute(integer("new_axis", 1)))
                .addNode(node("Mul", "square", "stack", "stack"))
                .addNode(node("Mul", "weighted", "square", "weights"))
                .addNode(sum("target", "weighted"))
                .addNode(gradient("target", List.of("x"), List.of("fixed"), List.of("dx"), "x_eval", "fixed"))
                .addOutput(number("dx", two));
        bothCpus(graph, List.of(HostValue.doubles(two, 9, 8), HostValue.doubles(two, 2, 4), HostValue.doubles(two, 6, 7)),
                new double[]{8, 24});
    }

    @Test void scattersSplitProjectionsBackThroughUnevenAndSqueezedChunks() throws Exception {
        var matrix = Shape.of(2, 4);
        var graph = GraphProto.newBuilder().setName("split_sequence_gradient")
                .addInput(number("x", matrix)).addInput(number("x_eval", matrix))
                .addInitializer(tensor("parts", OnnxTensor.INT64, Shape.of(3)).addAllInt64Data(List.of(1L, 0L, 3L)))
                .addInitializer(tensor("first", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addInitializer(tensor("width", OnnxTensor.INT64, SCALAR).addInt64Data(3))
                .addNode(node("Constant", "last").addAttribute(integer("value_int", -1)))
                .addNode(node("SplitToSequence", "chunks", "x", "parts")
                        .addAttribute(integer("axis", -1)).addAttribute(integer("keepdims", 0)))
                .addNode(node("SequenceAt", "tail", "chunks", "last"))
                .addNode(node("Mul", "square", "tail", "tail"))
                .addNode(sum("tail_sum", "square"))
                .addNode(node("SplitToSequence", "rows", "x").addAttribute(integer("keepdims", 0)))
                .addNode(node("SequenceAt", "head", "rows", "first"))
                .addNode(sum("head_sum", "head"))
                .addNode(node("Identity", "alias", "x"))
                .addNode(node("SplitToSequence", "uniform", "alias", "width").addAttribute(integer("axis", 1)))
                .addNode(node("SequenceAt", "remainder", "uniform", "last"))
                .addNode(sum("remainder_sum", "remainder"))
                .addNode(node("Add", "subtotal", "tail_sum", "head_sum"))
                .addNode(node("Add", "target", "subtotal", "remainder_sum"))
                .addNode(gradient("target", List.of("x"), List.of(), List.of("dx"), "x_eval"))
                .addOutput(number("dx", matrix));
        bothCpus(graph, List.of(HostValue.doubles(matrix, 8, 7, 6, 5, 4, 3, 2, 1),
                HostValue.doubles(matrix, 1, 2, 3, 4, 5, 6, 7, 8)), new double[]{1, 5, 7, 10, 0, 12, 14, 17});
    }

    @Test void concatenatesRuntimeOrderOfUnevenSplitPiecesAndInsertedTensor() throws Exception {
        var three = Shape.of(3);
        var two = Shape.of(2);
        var graph = GraphProto.newBuilder().setName("runtime_concat_gradient")
                .addInput(number("x", three)).addInput(number("y", two))
                .addInput(number("x_eval", three)).addInput(number("y_eval", two))
                .addInput(index("insert", SCALAR)).addInput(index("insert_eval", SCALAR))
                .addInitializer(tensor("parts", OnnxTensor.INT64, two).addInt64Data(1).addInt64Data(2))
                .addInitializer(tensor("weights", FLOAT, Shape.of(5)).addAllDoubleData(List.of(1d, 2d, 3d, 4d, 5d)))
                .addNode(node("SplitToSequence", "chunks", "x", "parts"))
                .addNode(node("SequenceInsert", "edited", "chunks", "y", "insert"))
                .addNode(node("ConcatFromSequence", "joined", "edited").addAttribute(integer("axis", -1)))
                .addNode(node("Mul", "square", "joined", "joined"))
                .addNode(node("Mul", "weighted", "square", "weights"))
                .addNode(sum("target", "weighted"))
                .addNode(gradient("target", List.of("x", "y"), List.of("insert"), List.of("dx", "dy"),
                        "x_eval", "y_eval", "insert_eval"))
                .addOutput(number("dx", three)).addOutput(number("dy", two));
        bothCpusAt(graph,
                at(concatPoint(-1), new double[]{4, 24, 40}, new double[]{20, 36}),
                at(concatPoint(2), new double[]{4, 12, 24}, new double[]{40, 60}),
                // Packed positions are checked by a gather in the tensor graph.
                invalid(concatPoint(-3), "Index is outside its data axis"));
    }

    private static List<Value> concatPoint(long insert) {
        var three = Shape.of(3);
        var two = Shape.of(2);
        return List.of(HostValue.doubles(three, 1, 2, 3), HostValue.doubles(two, 4, 5),
                HostValue.doubles(three, 2, 3, 4), HostValue.doubles(two, 5, 6),
                HostValue.longs(SCALAR, 1), HostValue.longs(SCALAR, insert));
    }

    @Test void differentiatesMappedRowsWithDenseArgumentsAndLexicalCaptures() throws Exception {
        var body = GraphProto.newBuilder().setName("mapped_body")
                .addInput(number("element", SCALAR)).addInput(number("factor", SCALAR)).addInput(number("gain", SCALAR))
                .addInitializer(tensor("local_bias", FLOAT, SCALAR).addDoubleData(1))
                .addNode(node("Mul", "weighted", "element", "factor"))
                .addNode(node("Mul", "scaled", "weighted", "gain"))
                .addNode(node("Add", "offset", "scaled", "local_bias"))
                .addNode(node("Add", "result", "offset", "bias"))
                .addOutput(number("weighted", SCALAR)).addOutput(number("result", SCALAR));
        var graph = GraphProto.newBuilder().setName("mapped_sequence_gradient")
                .addInput(number("x", SCALAR)).addInput(number("scale", SCALAR)).addInput(number("bias", SCALAR))
                .addInput(number("x_eval", SCALAR)).addInput(number("scale_eval", SCALAR)).addInput(number("bias_eval", SCALAR))
                .addInput(index("factor_at", SCALAR)).addInput(index("factor_at_eval", SCALAR))
                .addInput(index("row", SCALAR)).addInput(index("row_eval", SCALAR))
                .addInitializer(tensor("one", FLOAT, SCALAR).addDoubleData(1))
                .addInitializer(tensor("two", FLOAT, SCALAR).addDoubleData(2))
                .addInitializer(tensor("local_bias", FLOAT, SCALAR).addDoubleData(7))
                .addNode(node("SequenceConstruct", "elements", "x", "x"))
                .addNode(node("SequenceConstruct", "base_factors", "one"))
                .addNode(node("SequenceInsert", "factors", "base_factors", "two", "factor_at"))
                .addNode(node("SequenceMap", "weightings", "elements", "factors", "scale").addOutput("results")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(node("SequenceAt", "last_weighting", "weightings", "row"))
                .addNode(node("ConcatFromSequence", "joined", "results")
                        .addAttribute(integer("axis", 0)).addAttribute(integer("new_axis", 1)))
                .addNode(node("Mul", "square", "joined", "joined"))
                .addNode(sum("total", "square"))
                .addNode(node("Mul", "outer_weighting", "last_weighting", "local_bias"))
                .addNode(node("Add", "target", "total", "outer_weighting"))
                .addNode(gradient("target", List.of("x"), List.of("scale", "bias", "factor_at", "row"), List.of("dx"),
                        "x_eval", "scale_eval", "bias_eval", "factor_at_eval", "row_eval"))
                .addOutput(number("dx", SCALAR));
        bothCpusAt(graph, new Onnx.ExportOptions(true, false), at(List.of(
                HostValue.doubles(SCALAR, 99), HostValue.doubles(SCALAR, 7), HostValue.doubles(SCALAR, 8),
                HostValue.doubles(SCALAR, 2), HostValue.doubles(SCALAR, 3), HostValue.doubles(SCALAR, 5),
                HostValue.longs(SCALAR, 1), HostValue.longs(SCALAR, 0), HostValue.longs(SCALAR, -2), HostValue.longs(SCALAR, -1)),
                new double[]{295}));
    }

    @Test void gradientUsesPackedValuesAndMemberDimensionsFromTheReplacementSequence() throws Exception {
        var type = new ValueType.Sequence(new ValueType.Tensor(FLOAT.descriptor(Shape.unranked())));
        var domain = OnnxMapAdjointOps.DOMAIN;
        var graph = GraphProto.newBuilder().setName("replacement_sequence_layout")
                .addInput(number("x", SCALAR))
                .addInput(OnnxValueTypes.port("items", type)).addInput(OnnxValueTypes.port("point", type))
                .addNode(node("SequencePack", "data", "items").setDomain(domain))
                .addNode(node("SequenceLayout", "lanes", "items").setDomain(domain).addOutput("dims").addOutput("offsets"))
                .addNode(sum("data_sum", "data"))
                .addNode(sum("dimension_sum", "dims"))
                .addNode(node("Cast", "dimension_weight", "dimension_sum").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Add", "coefficient", "data_sum", "dimension_weight"))
                .addNode(node("Mul", "y", "x", "coefficient"))
                .addNode(gradient("y", List.of("x"), List.of("items"), List.of("dx"), "x", "point"))
                .addOutput(number("dx", SCALAR));
        var original = SequenceValue.of(type.element(), List.of(HostValue.doubles(SCALAR, 91)));
        var point = SequenceValue.of(type.element(), List.of(HostValue.doubles(Shape.of(2), 2, -3),
                HostValue.doubles(Shape.of(0, 2))));
        bothCpusAt(graph, new Onnx.ExportOptions(true, false),
                at(List.of(HostValue.doubles(SCALAR, 7), original, point), new double[]{3}));
    }

    private void bothCpus(GraphProto.Builder graph, List<Value> inputs, double[]... expected) throws Exception {
        bothCpusAt(graph, at(inputs, expected));
    }

    private record Point(List<Value> inputs, double[][] expected, String failure) {}

    private static Point at(List<Value> inputs, double[]... expected) {
        return new Point(inputs, expected, null);
    }

    private static Point invalid(List<Value> inputs, String failure) {
        return new Point(inputs, null, failure);
    }

    private void bothCpusAt(GraphProto.Builder graph, Point... points) throws Exception {
        bothCpusAt(graph, Onnx.ExportOptions.DEFAULT, points);
    }

    private ModelArtifact reopen(GraphProto.Builder graph) throws IOException {
        var source = directory.resolve("source.onnx");
        var wire = ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1));
        if (graph.getNodeList().stream().anyMatch(OnnxSequenceAdjointOps::matches))
            wire.addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(OnnxMapAdjointOps.DOMAIN)
                    .setVersion(OnnxMapAdjointOps.VERSION));
        Files.write(source, wire.build().toByteArray());
        var artifact = directory.resolve("gradient.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        return Artifacts.load(artifact);
    }

    private void bothCpusAt(GraphProto.Builder graph, Onnx.ExportOptions options, Point... points) throws Exception {
        var nativeModel = reopen(graph);
        var reexported = directory.resolve("exported.onnx");
        Onnx.write(reexported, nativeModel, Onnx.WeightStorage.AUTO, options);
        verifyOnBothCpus(List.of(nativeModel, Onnx.read(reexported)), points);
    }

    private static void verifyOnBothCpus(List<ModelArtifact> variants, Point... points) throws Exception {
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (var model : variants) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        for (var point : points) {
                            if (point.failure() != null) {
                                var error = assertThrows(IllegalArgumentException.class, () -> session.runValues(point.inputs()), backend);
                                assertTrue(error.getMessage().contains(point.failure()), error::getMessage);
                                continue;
                            }
                            var results = session.runValues(point.inputs());
                            for (int i = 0; i < point.expected().length; i++)
                                assertArrayEquals(point.expected()[i], ((HostValue) results.get(i)).toDoubleArray(), 0d, backend);
                        }
                    }
                }
            }
        }
    }

    private static NodeProto.Builder gradient(String target, List<String> xs, List<String> zs, List<String> outputs, String... point) {
        var gradient = NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient").addAllInput(List.of(point))
                .addAllOutput(outputs).addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8(target))).addAttribute(names("xs", xs));
        if (!zs.isEmpty()) gradient.addAttribute(names("zs", zs));
        return gradient;
    }

    private static AttributeProto.Builder names(String name, List<String> values) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS)
                .addAllStrings(values.stream().map(ByteString::copyFromUtf8).toList());
    }

    private static NodeProto.Builder sum(String output, String input) {
        return node("ReduceSum", output, input).addAttribute(integer("keepdims", 0));
    }

    private static ValueInfoProto.Builder number(String name, Shape shape) {
        return valueInfo(name, FLOAT.descriptor(shape));
    }

    private static ValueInfoProto.Builder index(String name, Shape shape) {
        return valueInfo(name, OnnxTensor.INT64.descriptor(shape));
    }
}
