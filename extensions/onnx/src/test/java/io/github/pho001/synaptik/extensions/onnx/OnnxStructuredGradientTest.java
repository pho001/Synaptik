package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.OptionalValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorAnnotation;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxStructuredGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final Shape SCALAR = Shape.scalar();
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT64;
    @TempDir Path directory;

    @Test void replaysFixedStringPredicateAndOptionalSequenceAtTheReplacementPoint() throws Exception {
        var text = new ValueType.Text(SCALAR);
        var yes = GraphProto.newBuilder().setName("scaled_square")
                .addNode(node("Mul", "square", "x", "x")).addNode(node("Mul", "weighted", "square", "weight"))
                .addOutput(numberPort("weighted"));
        var no = GraphProto.newBuilder().setName("negative")
                .addNode(node("Neg", "negative_x", "x")).addOutput(numberPort("negative_x"));
        var graph = GraphProto.newBuilder().setName("fixed_structured_gradient")
                .addInput(numberPort("x")).addInput(numberPort("replacement"))
                .addInput(OnnxValueTypes.port("key", text)).addInput(OnnxValueTypes.port("new_key", text))
                .addInput(numberPort("scale")).addInput(numberPort("new_scale"))
                .addInitializer(TensorProto.newBuilder().setName("wanted").setDataType(OnnxValueTypes.STRING)
                        .addStringData(ByteString.copyFromUtf8("chosen")))
                .addInitializer(tensor("at", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addNode(node("Equal", "predicate", "key", "wanted"))
                .addNode(node("SequenceConstruct", "initial", "scale"))
                .addNode(node("SequenceInsert", "sequence", "initial", "scale"))
                .addNode(node("Optional", "wrapped", "sequence"))
                .addNode(node("OptionalGetElement", "values", "wrapped"))
                .addNode(node("SequenceAt", "weight", "values", "at"))
                .addNode(node("If", "y", "predicate")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(gradient("y", List.of("x"), List.of("key", "scale"), "replacement", "new_key", "new_scale"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(new Example(List.of(number(11), number(3), word("other"), word("chosen"), number(2), number(7)), 42),
                new Example(List.of(number(11), number(3), word("chosen"), word("other"), number(2), number(7)), -1)));
    }

    @Test void gradientSpecializesADenseBranchUsingTheReplacementRankAndCondition() throws Exception {
        var choice = OnnxTensor.BOOL.descriptor(SCALAR);
        var vector = Shape.of(2);
        var matrix = Shape.of(2, 2);
        var yes = GraphProto.newBuilder().setName("sum_squares")
                .addNode(node("Mul", "squares", "data", "data"))
                .addNode(node("ReduceSum", "total", "squares").addAttribute(integer("keepdims", 0)))
                .addOutput(numberPort("total"));
        var no = GraphProto.newBuilder().setName("negative_sum")
                .addNode(node("ReduceSum", "total", "data").addAttribute(integer("keepdims", 0)))
                .addNode(node("Neg", "negative", "total")).addOutput(numberPort("negative"));
        var graph = GraphProto.newBuilder().setName("dense_branch_replacement_rank")
                .addInput(numberPort("scale"))
                .addInput(valueInfo("choose", choice)).addInput(valueInfo("choose_at", choice))
                .addInput(valueInfo("data", FLOAT.descriptor(Shape.unranked()))).addInput(valueInfo("point", FLOAT.descriptor(matrix)))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addNode(node("If", "factor", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(node("Mul", "loss", "factor", "scale"))
                .addNode(gradient("loss", List.of("scale"), List.of("choose", "data"), "scale", "choose_at", "point"))
                .addOutput(numberPort("derivative"));
        var data = HostValue.doubles(vector, 2, 3);
        var point = HostValue.doubles(matrix, 1, 2, 3, 4);
        bothCpusWithUnrankedInput(graph, 19, "'data' (DOUBLE)", List.of(
                new Example(List.of(number(2), flag(false), flag(true), data, point, word("")), 30),
                new Example(List.of(number(2), flag(true), flag(false), data, point, word("")), -10)));
    }

    @Test void gradientSpecializesBothPointsOfAnInitializerBackedSelector() throws Exception {
        var choice = OnnxTensor.BOOL.descriptor(SCALAR);
        var vector = Shape.of(2);
        var matrix = Shape.of(2, 2);
        var yes = GraphProto.newBuilder().setName("sum")
                .addNode(node("ReduceSum", "total", "data").addAttribute(integer("keepdims", 0)))
                .addOutput(numberPort("total"));
        var no = GraphProto.newBuilder().setName("negative_sum")
                .addNode(node("ReduceSum", "total", "data").addAttribute(integer("keepdims", 0)))
                .addNode(node("Neg", "negative", "total")).addOutput(numberPort("negative"));
        var replay = GraphProto.newBuilder().setName("replacement_point").setDocString("Gradient refers to the enclosing loss.")
                .addNode(node("Not", "replacement_selector", "replacement_condition"))
                .addNode(gradient("loss", List.of("scale"), List.of("data", "choose"),
                        "scale", "point", "replacement_selector").setOutput(0, "inner"))
                .addOutput(numberPort("inner"));
        var unchanged = GraphProto.newBuilder().setName("original_point").addOutput(numberPort("fixed"));
        var graph = GraphProto.newBuilder().setName("replacement_of_folded_selector")
                .addInput(numberPort("scale"))
                .addInput(valueInfo("data", FLOAT.descriptor(Shape.unranked()))).addInput(valueInfo("point", FLOAT.descriptor(matrix)))
                .addInput(valueInfo("replacement_condition", choice))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addInitializer(tensor("choose", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("differentiate", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("If", "factor", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(node("Mul", "loss", "factor", "scale"))
                .addNode(gradient("loss", List.of("scale"), List.of("data"), "scale", "point").setOutput(0, "fixed"))
                .addNode(node("If", "changed", "differentiate")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(replay))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(unchanged)))
                .addNode(node("Sub", "difference", "fixed", "changed"))
                .addOutput(numberPort("difference"));
        var data = HostValue.doubles(vector, 2, 3);
        var point = HostValue.doubles(matrix, 1, 2, 3, 4);
        bothCpusWithUnrankedInput(graph, 19, "'data' (DOUBLE)", List.of(
                new Example(List.of(number(2), data, point, flag(false), word("")), 0),
                new Example(List.of(number(2), data, point, flag(true), word("")), 20)));
    }

    @Test void gradientRebindsThePointOfANestedGradientInsideADenseBranch() throws Exception {
        var choice = OnnxTensor.BOOL.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("differentiate_square")
                .addNode(node("Mul", "square", "data", "data"))
                .addNode(gradient("square", List.of("data"), List.of(), "probe").setOutput(0, "inner_derivative"))
                .addOutput(numberPort("inner_derivative"));
        var no = GraphProto.newBuilder().setName("use_data").addOutput(numberPort("data"));
        var graph = GraphProto.newBuilder().setName("nested_derivative_at_new_point")
                .addInput(numberPort("scale")).addInput(numberPort("data"))
                .addInput(numberPort("probe")).addInput(numberPort("point")).addInput(valueInfo("choose", choice))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addNode(node("If", "factor", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(node("Mul", "loss", "factor", "scale"))
                .addNode(gradient("loss", List.of("scale"), List.of("probe", "choose", "data"),
                        "scale", "point", "choose", "data"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(
                new Example(List.of(number(7), number(2), number(3), number(5), flag(true), word("")), 10),
                new Example(List.of(number(7), number(2), number(3), number(5), flag(false), word("")), 2)));
    }

    @Test void gradientKeepsAWindowDeclarationWhenRebindingADenseReductionAxis() throws Exception {
        var sourceType = FLOAT.descriptor(Shape.of(3));
        var axis = OnnxTensor.INT64.descriptor(Shape.of(1));
        var graph = GraphProto.newBuilder().setName("declared_reduction_window")
                .addInput(valueInfo("x", sourceType)).addInput(numberPort("scale"))
                .addInput(valueInfo("end", axis)).addInput(valueInfo("new_end", axis)).addInput(valueInfo("new_axis", axis))
                .addInitializer(tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addInitializer(tensor("axis", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addValueInfo(valueInfo("window", FLOAT.descriptor(Shape.of(2))))
                .addNode(node("Slice", "window", "x", "start", "end"))
                .addNode(node("Mul", "scaled", "window", "scale"))
                .addNode(node("ReduceSum", "loss", "scaled", "axis").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("scale"), List.of("x", "end", "axis"), "scale", "x", "new_end", "new_axis"))
                .addOutput(numberPort("derivative")).addOutput(valueInfo("scaled", FLOAT.descriptor(Shape.unranked())));
        var source = directory.resolve("declared-reduction-window.onnx");
        writeSource(source, graph);
        var saved = directory.resolve("declared-reduction-window.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var model = Artifacts.load(saved);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var x = HostValue.doubles(Shape.of(3), 2, 3, 5);
            var end = HostValue.longs(Shape.of(1), 2);
            var reduction = HostValue.longs(Shape.of(1), 0);
            assertEquals(5, session.run(List.of(x, number(3), end, end, reduction)).getFirst().toDoubleArray()[0], 0);
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(x, number(3), end, HostValue.longs(Shape.of(1), 1), reduction)));
        }
    }

    @Test void gradientUsesALocalDrawForItsFixedTextDependency() throws Exception {
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var scalarText = new ValueType.Text(SCALAR);
        var pair = new ValueType.Text(Shape.of(2));
        var triple = new ValueType.Text(Shape.of(3));
        var keep = GraphProto.newBuilder().setName("keep").addOutput(OnnxValueTypes.port("pair", pair));
        var drop = GraphProto.newBuilder().setName("drop").addOutput(OnnxValueTypes.port("triple", triple));
        var random = GraphProto.newBuilder().setName("random_text")
                .setDocString("A scoped region with a nondifferentiable publication.")
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Dropout", "drawn", "scale", "", "training").addOutput("mask").addAttribute(integer("seed", 91)))
                .addNode(node("If", "words", "mask")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(keep))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(drop)))
                .addOutput(OnnxValueTypes.port("words", new ValueType.Text(Shape.unranked())));
        var fixed = GraphProto.newBuilder().setName("fixed_text").addOutput(OnnxValueTypes.port("original", scalarText));
        var graph = GraphProto.newBuilder().setName("fixed_text_rng_at_point")
                .addInput(numberPort("scale")).addInput(valueInfo("at", bool))
                .addInput(OnnxValueTypes.port("original", scalarText))
                .addInput(OnnxValueTypes.port("pair", pair)).addInput(OnnxValueTypes.port("triple", triple))
                .addInitializer(tensor("disabled", OnnxTensor.BOOL, SCALAR).addInt32Data(0))
                .addNode(node("If", "selected", "disabled")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(random))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(fixed)))
                .addNode(node("Size", "length", "selected"))
                .addNode(node("Cast", "factor", "length").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "loss", "scale", "factor"))
                .addNode(gradient("loss", List.of("scale"), List.of("disabled", "original", "pair", "triple"),
                        "scale", "at", "original", "pair", "triple"))
                .addOutput(numberPort("derivative")).addOutput(numberPort("loss"));
        var source = directory.resolve("fixed-text-rng.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var actual = session.runValues(List.of(number(7), flag(true), word("a"),
                    StringTensorValue.of(Shape.of(2), List.of("b", "c")),
                    StringTensorValue.of(Shape.of(3), List.of("d", "e", "f"))));
            assertEquals(splitmix(91, before[1]) < 0 ? 2 : 3, ((HostValue) actual.getFirst()).toDoubleArray()[0], 0);
            assertEquals(7, ((HostValue) actual.getLast()).toDoubleArray()[0], 0);
            assertArrayEquals(before, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @Test void gradientRebindsAFixedStringBranchAtItsReplacementCondition() throws Exception {
        var text = new ValueType.Text(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("selected_text")
                .addNode(node("Identity", "output", "key")).addOutput(OnnxValueTypes.port("output", text));
        var no = GraphProto.newBuilder().setName("other_text")
                .addNode(node("Identity", "output", "other")).addOutput(OnnxValueTypes.port("output", text));
        var graph = GraphProto.newBuilder().setName("fixed_control_gradient")
                .addInput(numberPort("x")).addInput(valueInfo("choose", flag)).addInput(valueInfo("replacement", flag))
                .addInput(OnnxValueTypes.port("key", text)).addInput(OnnxValueTypes.port("other", text))
                .addNode(node("If", "selected", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(node("Equal", "matches", "selected", "key"))
                .addNode(node("Cast", "factor", "matches").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("choose", "key", "other"), "x", "replacement", "key", "other"))
                .addOutput(numberPort("derivative"));
        var off = HostValue.copyOf(flag, new byte[]{0});
        var on = HostValue.copyOf(flag, new byte[]{1});
        bothCpus(graph, List.of(new Example(List.of(number(2), off, on, word("key"), word("else")), 1),
                new Example(List.of(number(2), on, off, word("key"), word("else")), 0)));
    }

    @Test void gradientRebindsAFixedStringBranchAtItsReplacementRank() throws Exception {
        var text = new ValueType.Text(Shape.unranked());
        var scalarText = new ValueType.Text(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(Shape.of(1));
        var yes = GraphProto.newBuilder().setName("selected_words")
                .addOutput(OnnxValueTypes.port("key", text));
        var no = GraphProto.newBuilder().setName("fallback_word")
                .addOutput(OnnxValueTypes.port("other", scalarText));
        var graph = GraphProto.newBuilder().setName("fixed_branch_replacement_rank")
                .addInput(numberPort("x")).addInput(valueInfo("choose", flag)).addInput(valueInfo("replacement", flag))
                .addInput(OnnxValueTypes.port("key", text)).addInput(OnnxValueTypes.port("other", scalarText))
                .addInput(OnnxValueTypes.port("point", new ValueType.Text(Shape.of(2, 2))))
                .addNode(node("Not", "predicate", "choose"))
                .addNode(node("If", "selected", "predicate")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(node("Size", "count", "selected"))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("choose", "key", "other"), "x", "replacement", "point", "other"))
                .addOutput(numberPort("derivative"));
        var off = HostValue.copyOf(flag, new byte[]{0});
        var on = HostValue.copyOf(flag, new byte[]{1});
        var point = StringTensorValue.of(Shape.of(2, 2), List.of("a", "b", "c", "d"));
        bothCpusWithUnrankedInput(graph, 19, "'key' (STRING)",
                List.of(new Example(List.of(number(2), on, off, word("key"), word("else"), point), 4),
                new Example(List.of(number(2), off, on, word("key"), word("else"), point), 1)));
    }

    @Test void gradientSpecializesAGenericStringScanAtTheReplacementStreamRank() throws Exception {
        var anyText = new ValueType.Text(Shape.unranked());
        var replacementShape = Shape.of(2, 3);
        var row = GraphProto.newBuilder().setName("text_member")
                .addInput(OnnxValueTypes.port("item", anyText))
                .addNode(node("Identity", "copy", "item"))
                .addOutput(OnnxValueTypes.port("copy", anyText));
        var graph = GraphProto.newBuilder().setName("scan_replacement_stream")
                .addInput(numberPort("x"))
                .addInput(OnnxValueTypes.port("words", anyText))
                .addInput(OnnxValueTypes.port("point", new ValueType.Text(replacementShape)))
                .addNode(node("Scan", "history", "words").addAttribute(body(row))
                        .addAttribute(integer("num_scan_inputs", 1)))
                .addNode(node("Size", "count", "history"))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("words"), "x", "point"))
                .addOutput(numberPort("derivative"));
        var initial = StringTensorValue.of(Shape.of(2), List.of("a", "b"));
        var replacement = StringTensorValue.of(replacementShape, List.of("1", "2", "3", "4", "5", "6"));
        bothCpusWithUnrankedInput(graph, 19, "'words' (STRING)",
                List.of(new Example(List.of(number(2), initial, replacement), 6)));
    }

    @Test void gradientSpecializesAGenericStringScanAtTheReplacementCarryRank() throws Exception {
        var anyText = new ValueType.Text(Shape.unranked());
        var replacementShape = Shape.of(1, 3);
        var row = GraphProto.newBuilder().setName("text_carry")
                .addInput(OnnxValueTypes.port("state", anyText))
                .addInput(OnnxValueTypes.port("item", new ValueType.Text(SCALAR)))
                .addNode(node("Identity", "next", "state"))
                .addOutput(OnnxValueTypes.port("next", anyText));
        var graph = GraphProto.newBuilder().setName("scan_replacement_carry")
                .addInput(numberPort("x"))
                .addInput(OnnxValueTypes.port("initial", anyText))
                .addInput(OnnxValueTypes.port("words", new ValueType.Text(Shape.of(2))))
                .addInput(OnnxValueTypes.port("point", new ValueType.Text(replacementShape)))
                .addNode(node("Scan", "last", "initial", "words").addAttribute(body(row))
                        .addAttribute(integer("num_scan_inputs", 1)))
                .addNode(node("Size", "count", "last"))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("initial", "words"), "x", "point", "words"))
                .addOutput(numberPort("derivative"));
        var old = StringTensorValue.of(Shape.of(2), List.of("first", "second"));
        var replacement = StringTensorValue.of(replacementShape, List.of("a", "b", "c"));
        bothCpusWithUnrankedInput(graph, 19, "'initial' (STRING)",
                List.of(new Example(List.of(number(2), old, old, replacement), 3)));
    }

    @Test void gradientRebindsAFixedSequenceMapAtItsReplacementCaptureRank() throws Exception {
        var text = new ValueType.Text(Shape.unranked());
        var marker = new ValueType.Text(SCALAR);
        var markers = new ValueType.Sequence(marker);
        var i64 = OnnxTensor.INT64.descriptor(SCALAR);
        var row = GraphProto.newBuilder().setName("gather_capture").setDocString("Replacement capture can have a different rank")
                .addInput(OnnxValueTypes.port("marker", marker))
                .addNode(node("Gather", "row", "words", "index"))
                .addOutput(OnnxValueTypes.port("row", text));
        var graph = GraphProto.newBuilder().setName("fixed_map_replacement_rank")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("words", text))
                .addInput(OnnxValueTypes.port("matrix", new ValueType.Text(Shape.of(2, 3))))
                .addInput(OnnxValueTypes.port("markers", markers))
                .addInput(valueInfo("index", i64)).addInput(valueInfo("slot", i64))
                .addNode(node("SequenceMap", "mapped", "markers").addAttribute(body(row)))
                .addNode(node("SequenceAt", "member", "mapped", "slot"))
                .addNode(node("Size", "count", "member"))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("words", "markers", "index", "slot"),
                        "point", "matrix", "markers", "index", "slot"))
                .addOutput(numberPort("derivative"));
        var words = StringTensorValue.of(Shape.of(2), List.of("g", "h"));
        var matrix = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        bothCpusWithUnrankedInput(graph, 19, "'words' (STRING)",
                List.of(new Example(List.of(number(2), number(5), words, matrix,
                SequenceValue.of(marker, List.of(word("m"))), HostValue.longs(SCALAR, -1), HostValue.longs(SCALAR, 0)), 30)));
    }

    @Test void gradientUsesTheDefaultActuallySelectedForTheInvocation() throws Exception {
        var text = new ValueType.Text(SCALAR);
        var graph = GraphProto.newBuilder().setName("gradient_with_default")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("labels", text))
                .addInitializer(TensorProto.newBuilder().setName("labels").setDataType(OnnxValueTypes.STRING)
                        .addStringData(ByteString.copyFromUtf8("1")))
                .addNode(node("Cast", "factor", "labels").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "factor"))
                .addNode(gradient("y", List.of("x"), List.of(), "point"))
                .addOutput(numberPort("derivative"));
        var path = directory.resolve("default-gradient.onnx");
        writeSource(path, graph);
        var model = Onnx.read(path);
        var arguments = List.of(number(11), number(5));
        var override = StringTensorValue.of(SCALAR, List.of("3"));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var baseline = (HostValue) session.runValues(arguments).getFirst();
            var overridden = (HostValue) session.runValues(arguments, java.util.Map.of("labels", override)).getFirst();
            var restored = (HostValue) session.runValues(arguments).getFirst();
            assertEquals(10, baseline.toDoubleArray()[0], 0, backend);
            assertEquals(30, overridden.toDoubleArray()[0], 0, backend);
            assertEquals(10, restored.toDoubleArray()[0], 0, backend);
        }
    }

    @Test void usesTheSecondStringSplitOutputAtTheReplacementPoint() throws Exception {
        var text = new ValueType.Text(SCALAR);
        var graph = GraphProto.newBuilder().setName("replacement_text_counts")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("words", text)).addInput(OnnxValueTypes.port("new_words", text))
                .addNode(node("StringSplit", "tokens", "words").addOutput("count")
                        .addAttribute(AttributeProto.newBuilder().setName("delimiter").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("|"))))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("words"), "point", "new_words"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, Onnx.ExportOptions.DEFAULT, 20, List.of(
                new Example(List.of(number(11), number(3), word("old"), word("a|b|")), 18),
                new Example(List.of(number(11), number(3), word("a|b|"), word("")), 6)));
    }

    @Test void rebindsVariableSplitLengthsWhenOnlyTheSecondOutputIsReachable() throws Exception {
        var text = new ValueType.Text(Shape.of(5));
        var sizes = OnnxTensor.INT64.descriptor(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("replacement_parts")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("words", text))
                .addInput(valueInfo("sizes", sizes)).addInput(valueInfo("new_sizes", sizes))
                .addNode(node("Split", "head", "words", "sizes").addOutput("tail"))
                .addNode(node("Size", "count", "tail"))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("words", "sizes"), "point", "words", "new_sizes"))
                .addOutput(numberPort("derivative"));
        var words = StringTensorValue.of(Shape.of(5), List.of("a", "", "λ", "犬\0", "e"));
        var before = HostValue.longs(Shape.of(2), 2, 3);
        bothCpus(graph, Onnx.ExportOptions.DEFAULT, 18, List.of(
                new Example(List.of(number(11), number(3), words, before, HostValue.longs(Shape.of(2), 1, 4)), 4),
                new Example(List.of(number(11), number(3), words, before, HostValue.longs(Shape.of(2), 5, 0)), 0)));
    }

    @Test void rebindsHostCenterCropWithDifferentRankAndSizes() throws Exception {
        var original = new ValueType.Text(Shape.unranked());
        var replacement = new ValueType.Text(Shape.of(2));
        var sizes = OnnxTensor.INT64.descriptor(Shape.of(1));
        var graph = GraphProto.newBuilder().setName("replacement_crop")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("words", original)).addInput(OnnxValueTypes.port("new_words", replacement))
                .addInput(valueInfo("sizes", sizes)).addInput(valueInfo("new_sizes", sizes))
                .addNode(node("CenterCropPad", "cropped", "words", "sizes")
                        .addAttribute(AttributeProto.newBuilder().setName("axes").setType(AttributeType.INTS).addInts(-1)))
                .addNode(node("Size", "count", "cropped"))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("words", "sizes"), "point", "new_words", "new_sizes"))
                .addOutput(numberPort("derivative"));
        var words = StringTensorValue.of(Shape.of(2, 3), List.of("猫\0", "b", "c", "d", "", "f"));
        var newWords = StringTensorValue.of(Shape.of(2), List.of("e\u0301", "犬"));
        var before = HostValue.longs(Shape.of(1), 3);
        bothCpusWithUnrankedInput(graph, 20, "'words' (STRING)", List.of(
                new Example(List.of(number(11), number(3), words, newWords, before, HostValue.longs(Shape.of(1), 5)), 30),
                new Example(List.of(number(11), number(3), words, newWords, before, HostValue.longs(Shape.of(1), 0)), 0)));
    }

    @Test void replaysGrayscaleDecodeWithDifferentSizeAndInvalidReplacementStream() throws Exception {
        var bytes = OnnxTensor.UINT8.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var graph = GraphProto.newBuilder().setName("replacement_decode")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("bytes", bytes)).addInput(valueInfo("new_bytes", bytes))
                .addNode(node("ImageDecoder", "picture", "bytes")
                        .addAttribute(AttributeProto.newBuilder().setName("pixel_format").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("Grayscale"))))
                .addNode(node("Size", "count", "picture"))
                .addNode(node("Cast", "factor", "count").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("bytes"), "point", "new_bytes"))
                .addOutput(numberPort("derivative"));
        var image = OnnxImageDecoderTest.ppm(1, 2, new int[]{255, 1, 0, 4, 5, 23});
        var larger = OnnxImageDecoderTest.ppm(3, 1, new int[]{10, 20, 30, 0, 8, 9, 1, 2, 3});
        var invalid = OnnxImageDecoderTest.bytes(new byte[]{0, 1, 2});
        bothCpus(graph, Onnx.ExportOptions.DEFAULT, 20, List.of(
                new Example(List.of(number(11), number(3), image, larger), 18),
                new Example(List.of(number(11), number(3), image, invalid), 0)));
    }

    @Test void replaysOnlyCountsFromUniqueAtTheNewSetOfLabels() throws Exception {
        var text = new ValueType.Text(Shape.of(4));
        var graph = GraphProto.newBuilder().setName("replacement_unique")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("labels", text)).addInput(OnnxValueTypes.port("new_labels", text))
                .addNode(node("Unique", "unused", "labels").addOutput("").addOutput("").addOutput("counts"))
                .addNode(node("Size", "classes", "counts"))
                .addNode(node("Cast", "factor", "classes").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("labels"), "point", "new_labels"))
                .addOutput(numberPort("derivative"));
        var labels = StringTensorValue.of(Shape.of(4), List.of("a", "a", "a", "a"));
        bothCpus(graph, List.of(new Example(List.of(number(11), number(3), labels,
                StringTensorValue.of(Shape.of(4), List.of("a", "", "", "猫\0"))), 3)));
    }

    @Test void textCastFactorIsEvaluatedFromReplacementLabels() throws Exception {
        var text = new ValueType.Text(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("replacement_parse")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("labels", text)).addInput(OnnxValueTypes.port("new_labels", text))
                .addNode(node("Cast", "scores", "labels").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("ReduceSum", "factor", "scores").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("labels"), "point", "new_labels"))
                .addOutput(numberPort("derivative"));
        var source = StringTensorValue.of(Shape.of(2), List.of("1", "2"));
        var point = StringTensorValue.of(Shape.of(2), List.of("-2.5", "7"));
        bothCpus(graph, List.of(new Example(List.of(number(11), number(3), source, point), 4.5)));
    }

    @Test void gradientUsesTheFittedScalerWithTheReplacementBatch() throws Exception {
        var features = Shape.ofDimensions(OnnxValueTypes.unknown(), Shape.of(2).dimension(0));
        var replacement = Shape.of(3, 2);
        var graph = GraphProto.newBuilder().setName("fitted_replacement")
                .addInput(numberPort("x"))
                .addInput(valueInfo("features", OnnxTensor.FLOAT32.descriptor(features)))
                .addInput(valueInfo("replacement", OnnxTensor.FLOAT32.descriptor(replacement)))
                .addInput(OnnxValueTypes.port("tag", new ValueType.Text(SCALAR)))
                .addNode(node("Scaler", "scaled", "features").setDomain("ai.onnx.ml")
                        .addAttribute(AttributeProto.newBuilder().setName("offset").setType(AttributeType.FLOATS)
                                .addFloats(1f).addFloats(2f))
                        .addAttribute(AttributeProto.newBuilder().setName("scale").setType(AttributeType.FLOATS)
                                .addFloats(2f).addFloats(3f)))
                .addNode(node("ReduceSum", "sum", "scaled").addAttribute(integer("keepdims", 0)))
                .addNode(node("Cast", "factor", "sum").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("features"), "x", "replacement"))
                .addOutput(numberPort("derivative"));
        var source = directory.resolve("fitted-replacement.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(3))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        bothCpus(source, Onnx.ExportOptions.DEFAULT,
                List.of(new Example(List.of(number(2), HostValue.floats(Shape.of(1, 2), 1, 2),
                        HostValue.floats(replacement, 1, 2, 2, 4, 3, 6), word("tag")), 24)));
    }

    @Test void gradientRebindsAFixedScopedAttentionModifierAtTheReplacementCapture() throws Exception {
        var attention = Shape.of(1, 1, 1, 1);
        var descriptor = FLOAT.descriptor(attention);
        var probability = GraphProto.newBuilder().setName("probability").setDocString("Apply a captured gain.")
                .addInput(valueInfo("phase", descriptor))
                .addNode(node("Mul", "weighted", "phase", "gain"))
                .addOutput(valueInfo("weighted", descriptor));
        var graph = GraphProto.newBuilder().setName("fixed_modifier_replacement")
                .addInput(numberPort("x")).addInput(numberPort("replacement"))
                .addInput(valueInfo("q", descriptor)).addInput(valueInfo("k", descriptor)).addInput(valueInfo("v", descriptor))
                .addInitializer(tensor("gain", FLOAT, SCALAR).addDoubleData(2))
                .addNode(node("FlexAttention", "a", "q", "k", "v").setDomain("ai.onnx.preview")
                        .addAttribute(AttributeProto.newBuilder().setName("prob_mod").setType(AttributeType.GRAPH).setG(probability)))
                .addNode(node("ReduceSum", "factor", "a").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("q", "k", "v", "gain"), "x", "q", "k", "v", "replacement"))
                .addOutput(numberPort("derivative"));
        var source = directory.resolve("fixed-modifier-replacement.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.preview").setVersion(1))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var zero = HostValue.doubles(attention, 0);
        var value = HostValue.doubles(attention, 4);
        bothCpus(source, Onnx.ExportOptions.DEFAULT,
                List.of(new Example(List.of(number(5), number(3), zero, zero, value), 12),
                        new Example(List.of(number(5), number(-1), zero, zero, value), -4)));
    }

    @Test void gradientSpecializesScopedAttentionWithoutReloadingTheModifier() throws Exception {
        var old = Shape.of(1, 1, 1, 1);
        var one = old.dimension(0);
        var depth = new DynamicDimension("depth");
        var keys = new DynamicDimension("keys");
        var initialQuery = Shape.ofDimensions(one, one, one, depth);
        var initialKey = Shape.ofDimensions(one, one, keys, depth);
        var initialValue = Shape.ofDimensions(one, one, keys, one);
        var initialPhase = Shape.ofDimensions(one, one, one, keys);
        var query = Shape.of(1, 1, 1, 2);
        var key = Shape.of(1, 1, 2, 2);
        var value = Shape.of(1, 1, 2, 1);
        var phaseInput = valueInfo("phase", FLOAT.descriptor(initialPhase));
        var probability = GraphProto.newBuilder().setName("probability").setDocString("Retain the lexical gain.")
                .addInput(phaseInput)
                .addInitializer(tensor("gain", FLOAT, SCALAR).addDoubleData(2))
                .addNode(node("Mul", "weighted", "phase", "gain"))
                .addOutput(phaseInput.clone().setName("weighted"))
                .addQuantizationAnnotation(TensorAnnotation.newBuilder().setTensorName("weighted")
                        .addQuantParameterTensorNames(StringStringEntryProto.newBuilder()
                                .setKey("SCALE_TENSOR").setValue("gain")));
        var graph = GraphProto.newBuilder().setName("scoped_modifier_specialization")
                .addInput(numberPort("x"))
                .addInput(valueInfo("q", FLOAT.descriptor(initialQuery)))
                .addInput(valueInfo("k", FLOAT.descriptor(initialKey)))
                .addInput(valueInfo("v", FLOAT.descriptor(initialValue)))
                .addInput(valueInfo("new_q", FLOAT.descriptor(query)))
                .addInput(valueInfo("new_k", FLOAT.descriptor(key)))
                .addInput(valueInfo("new_v", FLOAT.descriptor(value)))
                .addNode(node("FlexAttention", "a", "q", "k", "v").setDomain("ai.onnx.preview")
                        .addAttribute(AttributeProto.newBuilder().setName("prob_mod").setType(AttributeType.GRAPH).setG(probability)))
                .addNode(node("ReduceSum", "factor", "a").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("q", "k", "v"), "x", "new_q", "new_k", "new_v"))
                .addOutput(numberPort("derivative"));
        var source = directory.resolve("scoped-modifier-specialization.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.preview").setVersion(1))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var phases = Onnx.read(source).program().structuredInference().orElseThrow().root().steps().stream()
                .filter(StructuredGraph.If.class::isInstance).map(StructuredGraph.If.class::cast)
                .map(StructuredGraph.If::whenTrue)
                .filter(body -> body.description().filter(description -> description.name().equals("probability")).isPresent())
                .toList();
        assertEquals(2, phases.size());
        assertEquals(List.of(initialPhase, Shape.of(1, 1, 1, 2)), phases.stream()
                .map(body -> ((ValueType.Tensor) body.outputs().getFirst().type()).descriptor().shape()).toList());
        var state = phases.stream().map(body -> {
            assertEquals("Retain the lexical gain.", body.description().orElseThrow().document());
            var quantization = body.quantization().getFirst();
            assertEquals(body.outputs().getFirst().name(), quantization.tensor());
            var gain = quantization.parameters().get("SCALE_TENSOR");
            return body.steps().stream().filter(step -> step.outputs().getFirst().name().equals(gain))
                    .map(StructuredGraph.Kernel.class::cast).findFirst().orElseThrow().stateNames();
        }).toList();
        assertFalse(state.getFirst().isEmpty());
        assertEquals(state.getFirst(), state.getLast(), "Both lexical copies must read the first import's gain slot");
        var zero = HostValue.doubles(old, 0);
        bothCpus(source, Onnx.ExportOptions.DEFAULT, List.of(new Example(List.of(number(5), zero, zero, zero,
                HostValue.doubles(query, 0, 0), HostValue.doubles(key, 0, 0, 0, 0), HostValue.doubles(value, 2, 10)), 12)));
    }

    @Test void rebindsDenseReductionNegativeAxisAtTheReplacementRank() throws Exception {
        var originalShape = Shape.of(2, 3);
        var pointShape = Shape.of(2, 2, 3);
        var graph = GraphProto.newBuilder().setName("replacement_reduction_rank")
                .addInput(numberPort("x"))
                .addInput(valueInfo("scores", FLOAT.descriptor(originalShape)))
                .addInput(valueInfo("point", FLOAT.descriptor(Shape.unranked())))
                .addInput(OnnxValueTypes.port("marker", new ValueType.Text(SCALAR)))
                .addNode(node("ReduceMean", "averages", "scores").addAttribute(integer("keepdims", 0))
                        .addAttribute(AttributeProto.newBuilder().setName("axes").setType(AttributeType.INTS).addInts(-1)))
                .addNode(node("ReduceSum", "factor", "averages").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("scores"), "x", "point"))
                .addOutput(numberPort("derivative"));
        var original = HostValue.doubles(originalShape, 1, 2, 3, 4, 5, 6);
        var point = HostValue.doubles(pointShape, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3);
        bothCpusWithUnrankedInput(graph, 17, "'point' (DOUBLE)",
                List.of(new Example(List.of(number(2), original, point, word("marker")), 12)));
    }

    @Test void gradientReversesAllReplacementAxesBeforeFlattening() throws Exception {
        var previous = Shape.of(2, 3);
        var replacement = Shape.of(2, 2, 3);
        var graph = GraphProto.newBuilder().setName("replacement_default_permutation")
                .addInput(numberPort("x")).addInput(valueInfo("weight", FLOAT.descriptor(previous)))
                .addInput(valueInfo("replacement", FLOAT.descriptor(Shape.unranked())))
                .addInitializer(tensor("row_index", OnnxTensor.INT64, SCALAR).addInt64Data(1))
                .addNode(node("Transpose", "transposed", "weight"))
                .addNode(node("Flatten", "rows", "transposed").addAttribute(integer("axis", -1)))
                .addNode(node("Gather", "row", "rows", "row_index"))
                .addNode(node("ReduceSum", "factor", "row").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("weight"), "x", "replacement"))
                .addOutput(numberPort("derivative"));
        bothCpusWithUnrankedInput(graph, 19, "'replacement' (DOUBLE)",
                List.of(new Example(List.of(number(2), HostValue.doubles(previous, 1, 2, 3, 4, 5, 6),
                HostValue.doubles(replacement, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)), 14)));
    }

    @Test void rebindsUnsignedAndIntegralReductionFactorsAtTheReplacementPoint() throws Exception {
        var vector = Shape.of(2);
        var matrix = Shape.of(2, 2);
        var unsigned = OnnxTensor.UINT64;
        var integers = OnnxTensor.INT32;
        var graph = GraphProto.newBuilder().setName("replacement_integer_reduction_factors")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("unsigned", unsigned.descriptor(vector)))
                .addInput(valueInfo("new_unsigned", unsigned.descriptor(Shape.unranked())))
                .addInput(valueInfo("integers", integers.descriptor(vector)))
                .addInput(valueInfo("new_integers", integers.descriptor(vector)))
                .addInput(OnnxValueTypes.port("marker", new ValueType.Text(SCALAR)))
                .addInitializer(tensor("unsigned_scale", FLOAT, SCALAR).addDoubleData(0x1.0p-63))
                .addNode(node("ReduceMax", "maximum", "unsigned").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "total", "integers").addAttribute(integer("keepdims", 0)))
                .addNode(node("Cast", "wide_maximum", "maximum").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Cast", "wide_total", "total").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "scaled_maximum", "wide_maximum", "unsigned_scale"))
                .addNode(node("Add", "factor", "scaled_maximum", "wide_total"))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("unsigned", "integers"), "point", "new_unsigned", "new_integers"))
                .addOutput(numberPort("derivative"));
        var previousUnsigned = HostValue.copyOf(unsigned.descriptor(vector), MemorySegment.ofArray(new long[]{7, 9}));
        var replacementUnsigned = HostValue.copyOf(unsigned.descriptor(matrix),
                MemorySegment.ofArray(new long[]{5, Long.MIN_VALUE, 12, 0}));
        bothCpusWithUnrankedInput(graph, 19, "'new_unsigned' (UINT64)",
                List.of(new Example(List.of(number(2), number(3), previousUnsigned, replacementUnsigned,
                HostValue.ints(vector, 1, 2), HostValue.ints(vector, -4, 13), word("marker")), 60)));
    }

    @Test void rebindsFoldedSqueezeAndUnsqueezeAxesAtTheReplacementPoint() throws Exception {
        var shape = Shape.of(1, 2, 1);
        var axes = Shape.of(1);
        var data = FLOAT.descriptor(shape);
        var axis = OnnxTensor.INT64.descriptor(axes);
        var graph = GraphProto.newBuilder().setName("replacement_singleton_axes")
                .addInput(valueInfo("x", data))
                .addInput(valueInfo("squeeze_at", axis)).addInput(valueInfo("unsqueeze_at", axis))
                .addInitializer(tensor("squeeze_axis", OnnxTensor.INT64, axes).addInt64Data(0))
                .addInitializer(tensor("unsqueeze_axis", OnnxTensor.INT64, axes).addInt64Data(2))
                .addInitializer(tensor("first", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addNode(node("Squeeze", "matrix", "x", "squeeze_axis"))
                .addNode(node("Unsqueeze", "lifted", "matrix", "unsqueeze_axis"))
                .addNode(node("Gather", "selected", "lifted", "first").addAttribute(integer("axis", -1)))
                .addNode(node("ReduceSum", "loss", "selected").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("squeeze_axis", "unsqueeze_axis"),
                        "x", "squeeze_at", "unsqueeze_at"))
                .addOutput(valueInfo("derivative", data));
        var source = directory.resolve("singleton-gradient.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var input = HostValue.doubles(shape, 2, 3);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var original = session.run(List.of(input, HostValue.longs(axes, 0), HostValue.longs(axes, 2))).getFirst();
            var replacement = session.run(List.of(input, HostValue.longs(axes, 2), HostValue.longs(axes, 0))).getFirst();
            assertEquals(data, replacement.descriptor(), backend);
            assertArrayEquals(new double[]{1, 1}, original.toDoubleArray(), 0, backend);
            assertArrayEquals(new double[]{1, 0}, replacement.toDoubleArray(), 0, backend);
        }
    }

    @Test void rebindsFoldedPadWidthsAndAxesWithUnchangedDescriptors() throws Exception {
        var shape = Shape.of(2, 2);
        var padShape = Shape.of(2);
        var axisShape = Shape.of(1);
        var data = FLOAT.descriptor(shape);
        var graph = GraphProto.newBuilder().setName("replacement_pad_geometry")
                .addInput(valueInfo("x", data))
                .addInput(valueInfo("pads_at", OnnxTensor.INT64.descriptor(padShape)))
                .addInput(valueInfo("axes_at", OnnxTensor.INT64.descriptor(axisShape)))
                .addInitializer(tensor("pads", OnnxTensor.INT64, padShape).addInt64Data(1).addInt64Data(-1))
                .addInitializer(tensor("axes", OnnxTensor.INT64, axisShape).addInt64Data(0))
                .addInitializer(tensor("weights", FLOAT, shape)
                        .addDoubleData(2).addDoubleData(3).addDoubleData(5).addDoubleData(7))
                .addNode(node("Pad", "padded", "x", "pads", "", "axes"))
                .addNode(node("Mul", "weighted", "padded", "weights"))
                .addNode(node("ReduceSum", "loss", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("pads", "axes"), "x", "pads_at", "axes_at"))
                .addOutput(valueInfo("derivative", data));
        var source = directory.resolve("pad-gradient.onnx");
        writeSource(source, graph, 18);
        var model = Onnx.read(source);
        var input = HostValue.doubles(shape, 11, 13, 17, 19);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var original = session.run(List.of(input, HostValue.longs(padShape, 1, -1), HostValue.longs(axisShape, 0))).getFirst();
            var replacement = session.run(List.of(input, HostValue.longs(padShape, -1, 1), HostValue.longs(axisShape, 1))).getFirst();
            assertArrayEquals(new double[]{5, 7, 0, 0}, original.toDoubleArray(), 0, backend);
            assertArrayEquals(new double[]{0, 2, 0, 5}, replacement.toDoubleArray(), 0, backend);
        }
    }

    @Test void gradientRebindsFoldedBroadcastShapeAndTileCountsTogether() throws Exception {
        var data = FLOAT.descriptor(Shape.of(2));
        var vector = Shape.of(2);
        var geometry = OnnxTensor.INT64.descriptor(vector);
        var graph = GraphProto.newBuilder().setName("replacement_broadcast_tile")
                .addInput(valueInfo("x", data))
                .addInput(valueInfo("shape_at", geometry)).addInput(valueInfo("repeats_at", geometry))
                .addInitializer(tensor("shape", OnnxTensor.INT64, vector).addInt64Data(1).addInt64Data(2))
                .addInitializer(tensor("repeats", OnnxTensor.INT64, vector).addInt64Data(2).addInt64Data(1))
                .addNode(node("Expand", "expanded", "x", "shape"))
                .addNode(node("Tile", "tiled", "expanded", "repeats"))
                .addNode(node("ReduceSum", "loss", "tiled").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("shape", "repeats"), "x", "shape_at", "repeats_at"))
                .addOutput(valueInfo("derivative", data));
        var source = directory.resolve("broadcast-tile-gradient.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var x = HostValue.doubles(vector, 11, 13);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            for (int[] geometryAt : new int[][]{{1, 2, 2, 1, 2}, {3, 1, 1, 4, 12}, {0, 1, 1, 4, 0}}) {
                var result = session.run(List.of(x, HostValue.longs(vector, geometryAt[0], geometryAt[1]),
                        HostValue.longs(vector, geometryAt[2], geometryAt[3]))).getFirst();
                assertArrayEquals(new double[]{geometryAt[4], geometryAt[4]}, result.toDoubleArray(), 0, backend);
            }
        }
    }

    @Test void rejectsOutOfRangeReductionAxisAtTheReplacementRank() throws Exception {
        var graph = GraphProto.newBuilder().setName("replacement_reduction_axis_bounds")
                .addInput(numberPort("x"))
                .addInput(valueInfo("scores", FLOAT.descriptor(Shape.unranked())))
                .addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("marker", new ValueType.Text(SCALAR)))
                .addNode(node("ReduceMean", "averages", "scores").addAttribute(integer("keepdims", 0))
                        .addAttribute(AttributeProto.newBuilder().setName("axes").setType(AttributeType.INTS).addInts(-1)))
                .addNode(node("ReduceSum", "factor", "averages").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("scores"), "x", "point"))
                .addOutput(numberPort("derivative"));
        var source = directory.resolve("invalid_axis.onnx");
        writeSource(source, graph, 17);
        assertThrows(IOException.class, () -> Onnx.read(source));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void rebindsDynamicAndNamedLiteralReductionAxes(boolean literal) throws Exception {
        var shape = Shape.of(2, 3);
        var axesShape = Shape.of(1);
        var graph = GraphProto.newBuilder().setName("replacement_reduction_axes")
                .addInput(numberPort("x"))
                .addInput(valueInfo("scores", FLOAT.descriptor(shape)))
                .addInput(valueInfo("point_axes", OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))))
                .addInput(OnnxValueTypes.port("marker", new ValueType.Text(SCALAR)));
        if (literal) graph.addInitializer(tensor("axes", OnnxTensor.INT64, axesShape).addInt64Data(0));
        else graph.addInput(valueInfo("axes", OnnxTensor.INT64.descriptor(axesShape)));
        graph
                .addNode(node("ReduceMean", "averages", "scores", "axes").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "factor", "averages").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("scores", "axes"), "x", "scores", "point_axes"))
                .addOutput(numberPort("derivative"));
        var scores = HostValue.doubles(shape, 1, 2, 3, 4, 5, 6);
        var point = HostValue.longs(Shape.of(2), -2, -1);
        var marker = word("marker");
        List<Value> inputs = literal ? List.of(number(2), scores, point, marker)
                : List.of(number(2), scores, point, marker, HostValue.longs(axesShape, 0));
        bothCpus(graph, List.of(new Example(inputs, 3.5)));
    }

    @Test void rebindsFittedStringAndIntegerTablesAtTheReplacementPoint() throws Exception {
        var vector = new ValueType.Text(Shape.ofDimensions(OnnxValueTypes.unknown()));
        long code = (1L << 56) + 3;
        var graph = GraphProto.newBuilder().setName("replacement_label_tables")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("labels", vector)).addInput(OnnxValueTypes.port("new_labels", vector))
                .addNode(node("CategoryMapper", "code", "labels").setDomain("ai.onnx.ml")
                        .addAttribute(strings("cats_strings", "猫\0"))
                        .addAttribute(AttributeProto.newBuilder().setName("cats_int64s").setType(AttributeType.INTS).addInts(code))
                        .addAttribute(integer("default_int64", -3)))
                .addNode(node("LabelEncoder", "token", "code").setDomain("ai.onnx.ml")
                        .addAttribute(AttributeProto.newBuilder().setName("keys_int64s").setType(AttributeType.INTS).addInts(code))
                        .addAttribute(strings("values_strings", "e\u0301\0"))
                        .addAttribute(AttributeProto.newBuilder().setName("default_string").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("unknown"))))
                .addNode(node("LabelEncoder", "weights", "token").setDomain("ai.onnx.ml")
                        .addAttribute(strings("keys_strings", "e\u0301\0", "unknown"))
                        .addAttribute(AttributeProto.newBuilder().setName("values_floats").setType(AttributeType.FLOATS).addFloats(2).addFloats(-3)))
                .addNode(node("ReduceSum", "sum", "weights").addAttribute(integer("keepdims", 0)))
                .addNode(node("Cast", "factor", "sum").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("labels"), "point", "new_labels"))
                .addOutput(numberPort("derivative"));
        var source = directory.resolve("typed-labels.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(4))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var original = StringTensorValue.of(Shape.of(3), List.of("猫\0", "猫\0", "none"));
        bothCpus(source, Onnx.ExportOptions.DEFAULT, List.of(
                new Example(List.of(number(11), number(3), original, StringTensorValue.of(Shape.of(2), List.of("none", "none"))), -6),
                new Example(List.of(number(11), number(3), original, StringTensorValue.of(Shape.of(1), List.of("猫\0"))), 2),
                new Example(List.of(number(11), number(3), original, StringTensorValue.of(Shape.of(0), List.of())), 0)));
    }

    @Test void rebindsFittedTokenFeaturesAndIndicesAtTheReplacementPoint() throws Exception {
        var dynamic = Shape.ofDimensions(OnnxValueTypes.unknown());
        var text = new ValueType.Text(dynamic);
        var graph = GraphProto.newBuilder().setName("replacement_fitted_features")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("tokens", text)).addInput(OnnxValueTypes.port("new_tokens", text))
                .addInput(valueInfo("indices", OnnxTensor.INT64.descriptor(dynamic)))
                .addInput(valueInfo("new_indices", OnnxTensor.INT64.descriptor(dynamic)))
                .addNode(node("ArrayFeatureExtractor", "selected", "tokens", "indices").setDomain("ai.onnx.ml"))
                .addNode(node("OneHotEncoder", "one_hot", "selected").setDomain("ai.onnx.ml")
                        .addAttribute(strings("cats_strings", "猫\0", "β")))
                .addNode(node("TfIdfVectorizer", "tfidf", "selected").addAttribute(strings("pool_strings", "猫\0", "β"))
                        .addAttribute(integer("min_gram_length", 1)).addAttribute(integer("max_gram_length", 1))
                        .addAttribute(integer("max_skip_count", 0))
                        .addAttribute(AttributeProto.newBuilder().setName("mode").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("TFIDF")))
                        .addAttribute(AttributeProto.newBuilder().setName("ngram_counts").setType(AttributeType.INTS).addInts(0))
                        .addAttribute(AttributeProto.newBuilder().setName("ngram_indexes").setType(AttributeType.INTS).addInts(2).addInts(0))
                        .addAttribute(AttributeProto.newBuilder().setName("weights").setType(AttributeType.FLOATS).addFloats(2).addFloats(-3)))
                .addNode(node("ReduceSum", "n", "one_hot").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "w", "tfidf").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "sum", "n", "w"))
                .addNode(node("Cast", "factor", "sum").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("tokens", "indices"), "point", "new_tokens", "new_indices"))
                .addOutput(numberPort("derivative"));
        var source = directory.resolve("fitted-features.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(1))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var original = StringTensorValue.of(Shape.of(1), List.of("β"));
        var replacement = StringTensorValue.of(Shape.of(3), List.of("猫\0", "β", "other"));
        var indices = HostValue.longs(Shape.of(1), 0);
        bothCpus(source, Onnx.ExportOptions.DEFAULT, List.of(
                new Example(List.of(number(11), number(3), original, replacement, indices, HostValue.longs(Shape.of(4), 2, 1, 0, 0)), 4),
                new Example(List.of(number(11), number(3), original, replacement, indices, HostValue.longs(Shape.of(1), 1)), -2),
                new Example(List.of(number(11), number(3), original, replacement, indices, HostValue.longs(Shape.of(0))), 0)));
    }

    @Test void rebindsTextLayoutsAtAReplacementRankBeforeTakingTheGradient() throws Exception {
        var text = new ValueType.Text(Shape.of(2, 3));
        var vector = OnnxTensor.INT64.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var graph = GraphProto.newBuilder().setName("replacement_layout")
                .addInput(numberPort("x")).addInput(numberPort("point")).addInput(OnnxValueTypes.port("words", text))
                .addInput(valueInfo("shape", vector)).addInput(valueInfo("new_shape", vector))
                .addInitializer(tensor("row", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addNode(node("Reshape", "reshaped", "words", "shape"))
                .addNode(node("Transpose", "transposed", "reshaped"))
                .addNode(node("Gather", "selected", "transposed", "row"))
                .addNode(node("LabelEncoder", "weights", "selected").setDomain("ai.onnx.ml")
                        .addAttribute(strings("keys_strings", "a", "b", "c", "d", "e", "f"))
                        .addAttribute(AttributeProto.newBuilder().setName("values_floats").setType(AttributeType.FLOATS)
                                .addAllFloats(List.of(1f, 2f, 4f, 8f, 16f, 32f))))
                .addNode(node("ReduceSum", "sum", "weights").addAttribute(integer("keepdims", 0)))
                .addNode(node("Cast", "factor", "sum").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "y", "x", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("words", "shape"), "point", "words", "new_shape"))
                .addOutput(numberPort("derivative"));
        var source = directory.resolve("layout-gradient.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(4))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var words = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        var original = HostValue.longs(Shape.of(2), 2, 3);
        bothCpus(source, Onnx.ExportOptions.DEFAULT, List.of(
                new Example(List.of(number(3), number(7), words, original, HostValue.longs(Shape.of(2), 3, 2)), 21),
                new Example(List.of(number(3), number(7), words, original, HostValue.longs(Shape.of(1), 6)), 1),
                new Example(List.of(number(3), number(7), words, original, original), 9)));
    }

    private static AttributeProto.Builder strings(String name, String... values) {
        var attribute = AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS);
        for (String value : values) attribute.addStrings(ByteString.copyFromUtf8(value));
        return attribute;
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void distinguishesInactiveDropoutFromDrawsInStructuredGradient(boolean differentiated) throws Exception {
        var element = new ValueType.Tensor(FLOAT.descriptor(SCALAR));
        var optional = new ValueType.OptionalValue(element);
        var graph = GraphProto.newBuilder().setName("fixed_optional_dropout")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("option", optional)).addInput(OnnxValueTypes.port("new_option", optional))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(0))
                .addInitializer(tensor("present_factor", FLOAT, SCALAR).addDoubleData(7))
                .addInitializer(tensor("absent_factor", FLOAT, SCALAR).addDoubleData(2))
                .addNode(node("OptionalHasElement", "present", "option"))
                .addNode(node("Where", "factor", "present", "present_factor", "absent_factor"))
                .addNode(node("Dropout", "sampled", differentiated ? "x" : "factor", "", "training"))
                .addNode(node("Mul", "square", differentiated ? "sampled" : "x", differentiated ? "sampled" : "x"))
                .addNode(node("Mul", "target", "square", differentiated ? "factor" : "sampled"))
                .addNode(gradient("target", List.of("x"), List.of("option"), "point", "new_option"))
                .addOutput(numberPort("derivative"));
        var absent = OptionalValue.empty(element);
        var present = OptionalValue.of(element, number(123));
        bothCpus(graph, List.of(new Example(List.of(number(11), number(3), absent, present), 42),
                new Example(List.of(number(11), number(3), present, absent), 12)));
        graph.getInitializerBuilder(0).setInt32Data(0, 1);
        graph.addInput(numberPort("ratio")).addInput(numberPort("new_ratio"));
        graph.setNode(5, gradient("target", List.of("x"), List.of("option", "ratio"), "point", "new_option", "new_ratio"));
        graph.getNodeBuilder(2).setInput(1, "ratio").addOutput("mask").addAttribute(integer("seed", 91));
        graph.addNode(2, node("RandomUniform", "unpublished_prefix").addAttribute(
                AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS).addInts(5)));
        graph.addNode(gradient("target", List.of("x"), List.of("option", "ratio"), "x", "option", "ratio").setOutput(0, "same"))
                .addOutput(numberPort("same")).addOutput(valueInfo("mask", OnnxTensor.BOOL.descriptor(SCALAR)));
        var source = directory.resolve("active-dropout.onnx");
        writeSource(source, graph);
        var path = directory.resolve("active-dropout.synmodel");
        Artifacts.save(path, Onnx.read(source));
        var model = Artifacts.load(path);
        var state = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertTrue(draws(steps, "derivative"));
        assertFalse(draws(steps, "same"));
        var forbidden = directory.resolve("not-portable.onnx");
        assertTrue(assertThrows(IOException.class, () -> Onnx.write(forbidden, model)).getMessage().contains("RNG"));
        assertTrue(Files.notExists(forbidden));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                for (int step = 0; step < 4; step++) {
                    boolean kept = splitmix(91, entry[1] + 6 * step + 5) < 0;
                    var values = session.runValues(List.of(number(11), number(3), absent, present, number(0.5), number(0.5)));
                    assertEquals(kept, ((HostValue) values.get(2)).toByteArray()[0] != 0, backend);
                    assertEquals(kept ? (differentiated ? 168 : 84) : 0, ((HostValue) values.get(0)).toDoubleArray()[0], 0, backend);
                    assertEquals(kept ? (differentiated ? 176 : 88) : 0, ((HostValue) values.get(1)).toDoubleArray()[0], 0, backend);
                    assertArrayEquals(new long[]{entry[0], entry[1] + 6 * (step + 1)},
                            session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
                var beforeFailure = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(number(11), number(3), absent, present, number(0.5), number(1))), backend);
                assertArrayEquals(beforeFailure, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
    }

    @Test void gradientWithNewReductionRankThreadsAnIndependentDropoutPrefix() throws Exception {
        var vector = FLOAT.descriptor(Shape.of(2));
        var anyRank = new ValueType.Tensor(FLOAT.descriptor(Shape.unranked()));
        var graph = GraphProto.newBuilder().setName("rank_rebind_with_rng_prefix")
                .addInput(valueInfo("x", vector)).addInput(OnnxValueTypes.port("point", anyRank))
                .addInput(numberPort("base")).addInput(numberPort("prefix_ratio")).addInput(numberPort("point_ratio"))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Dropout", "unused", "base", "prefix_ratio", "training").addAttribute(integer("seed", 7)))
                .addNode(node("ReduceSum", "sum", "x").addAttribute(integer("keepdims", 0)))
                .addNode(node("Dropout", "sample", "sum", "", "training").addOutput("mask").addAttribute(integer("seed", 91)))
                .addNode(node("Mul", "y", "sample", "sample"))
                .addNode(gradient("y", List.of("x"), List.of("prefix_ratio"), "point", "point_ratio"))
                .addOutput(OnnxValueTypes.port("derivative", anyRank))
                .addOutput(valueInfo("mask", OnnxTensor.BOOL.descriptor(SCALAR)));
        var source = directory.resolve("rank-rebind-rng-prefix.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var original = HostValue.doubles(vector.shape(), 1, 2);
        var replacement = HostValue.doubles(Shape.of(1, 3), 1, 2, 3);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            for (int draws : List.of(1, 0)) {
                var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                var result = session.run(List.of(original, replacement, number(11), number(draws * 0.5), number((1 - draws) * 0.5)));
                boolean actual = splitmix(91, entry[1] + draws) < 0;
                boolean changed = splitmix(91, entry[1] + 1 - draws) < 0;
                assertEquals(actual, result.getLast().toByteArray()[0] != 0, backend);
                double expected = changed ? 48 : 0;
                assertArrayEquals(new double[]{expected, expected, expected}, result.getFirst().toDoubleArray(), 0, backend);
                assertArrayEquals(new long[]{entry[0], entry[1] + draws + 1},
                        session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            }
        }
    }

    @Test void gradientRebindsRecordedConditionalBeforeSlicingAtTheReplacementBounds() throws Exception {
        var shape = Shape.of(3);
        var vector = FLOAT.descriptor(shape);
        var anyRank = FLOAT.descriptor(Shape.unranked());
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var bounds = Shape.of(1);
        var index = OnnxTensor.INT64.descriptor(bounds);
        var yes = GraphProto.newBuilder().setName("draw")
                .addNode(node("Dropout", "drawn", "x", "", "training").addAttribute(integer("seed", 91)))
                .addOutput(valueInfo("drawn", anyRank));
        var no = GraphProto.newBuilder().setName("negate")
                .addInitializer(tensor("gain", FLOAT, SCALAR).addDoubleData(-3))
                .addNode(node("Mul", "negative", "x", "gain")).addOutput(valueInfo("negative", anyRank));
        var graph = GraphProto.newBuilder().setName("conditional_with_replacement_slice")
                .addInput(valueInfo("x", vector)).addInput(valueInfo("point", anyRank))
                .addInput(valueInfo("choose", flag)).addInput(valueInfo("choose_at", flag))
                .addInput(valueInfo("begin_at", index)).addInput(valueInfo("end_at", index))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("begin", OnnxTensor.INT64, bounds).addInt64Data(0))
                .addInitializer(tensor("end", OnnxTensor.INT64, bounds).addInt64Data(2))
                .addNode(node("If", "signal", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(node("Slice", "window", "signal", "begin", "end"))
                .addNode(node("ReduceSum", "loss", "window").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("choose", "begin", "end"), "point", "choose_at", "begin_at", "end_at"))
                .addOutput(valueInfo("derivative", anyRank));
        var source = directory.resolve("conditional-with-replacement-slice.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var x = HostValue.doubles(shape, 1, 2, 3);
        var point = HostValue.doubles(Shape.of(3, 2), 4, 5, 6, 7, 8, 9);
        var begin = HostValue.longs(bounds, 1);
        var end = HostValue.longs(bounds, 3);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var derivative = session.run(List.of(x, point, flag(true), flag(false), begin, end)).getFirst();
            assertEquals(point.descriptor(), derivative.descriptor(), backend);
            assertArrayEquals(new double[]{0, 0, -3, -3, -3, -3}, derivative.toDoubleArray(), 0, backend);
            var staged = new long[]{before[0], before[1] + 3};
            assertArrayEquals(staged, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            derivative = session.run(List.of(x, point, flag(false), flag(true), begin, end)).getFirst();
            var expected = new double[6];
            for (int lane = 2; lane < expected.length; lane++) expected[lane] = splitmix(91, staged[1] + lane) < 0 ? 2 : 0;
            assertArrayEquals(expected, derivative.toDoubleArray(), 0, backend);
            assertArrayEquals(staged, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    @Test void gradientEnablesAnOriginallyDisabledDropoutWithoutCommittingItsDraw() throws Exception {
        var shape = Shape.of(8);
        var data = FLOAT.descriptor(shape);
        var condition = OnnxTensor.BOOL.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("replacement_dropout_mode")
                .addInput(valueInfo("x", data)).addInput(valueInfo("enable", condition))
                .addInitializer(tensor("disabled", OnnxTensor.BOOL, SCALAR).addInt32Data(0))
                .addNode(node("Dropout", "selected", "x", "", "disabled").addAttribute(integer("seed", 91)))
                .addNode(node("ReduceSum", "loss", "selected").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("disabled"), "x", "enable"))
                .addNode(gradient("loss", List.of("x"), List.of("disabled"), "x", "enable").setOutput(0, "again"))
                .addOutput(valueInfo("selected", data))
                .addOutput(valueInfo("derivative", data)).addOutput(valueInfo("again", data));
        var source = directory.resolve("replacement-dropout-mode.onnx");
        writeSource(source, graph);
        var file = directory.resolve("replacement-dropout-mode.synmodel");
        Artifacts.save(file, Onnx.read(source));
        var model = Artifacts.load(file);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var x = HostValue.doubles(shape, 1, 2, 3, 4, 5, 6, 7, 8);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var before = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var disabled = session.run(List.of(x, flag(false)));
            assertArrayEquals(new double[]{1, 1, 1, 1, 1, 1, 1, 1}, disabled.get(1).toDoubleArray(), 0, backend);
            var active = session.run(List.of(x, flag(true)));
            var expected = new double[8];
            for (int i = 0; i < expected.length; i++) expected[i] = splitmix(91, before[1] + i) < 0 ? 2 : 0;
            assertArrayEquals(x.toDoubleArray(), active.getFirst().toDoubleArray(), 0, backend);
            assertArrayEquals(expected, active.get(1).toDoubleArray(), 0, backend);
            assertArrayEquals(expected, active.getLast().toDoubleArray(), 0, backend);
            assertArrayEquals(before, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void gradientOfLoopWindowSkipsUnvisitedLanesAndKeepsTheForwardRngCursor() throws Exception {
        var shape = Shape.of(3);
        var target = Shape.of(4);
        var vector = FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var bounds = Shape.of(1);
        var index = OnnxTensor.INT64.descriptor(bounds);
        var step = GraphProto.newBuilder().setName("draw_prefix_sum")
                .addInput(valueInfo("at", count)).addInput(valueInfo("active", flag))
                .addInitializer(tensor("zero", OnnxTensor.INT64, bounds).addInt64Data(0))
                .addNode(node("Unsqueeze", "bound", "at", "zero"))
                .addNode(node("Slice", "prefix", "x", "zero", "bound"))
                .addNode(node("ReduceSum", "sum", "prefix").addAttribute(integer("keepdims", 0)))
                .addNode(node("Dropout", "drawn", "sum", "", "training").addAttribute(integer("seed", 91)))
                .addOutput(valueInfo("active", flag)).addOutput(numberPort("drawn"));
        var graph = GraphProto.newBuilder().setName("recorded_loop_window")
                .addInput(valueInfo("x", vector))
                .addInput(valueInfo("point", FLOAT.descriptor(target)))
                .addInput(valueInfo("trips", count)).addInput(valueInfo("new_trips", count))
                .addInput(valueInfo("new_begin", index))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("begin", OnnxTensor.INT64, bounds).addInt64Data(0))
                .addInitializer(tensor("end", OnnxTensor.INT64, bounds).addInt64Data(2))
                .addNode(node("Loop", "history", "trips", "").addAttribute(body(step)))
                .addNode(node("Slice", "window", "history", "begin", "end"))
                .addNode(node("ReduceSum", "loss", "window").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("loss", List.of("x"), List.of("trips", "begin"), "point", "new_trips", "new_begin"))
                .addOutput(valueInfo("derivative", FLOAT.descriptor(target)));
        var source = directory.resolve("recorded-loop-window.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var x = HostValue.doubles(shape, 2, 3, Double.NaN);
        var point = HostValue.doubles(target, 7, 11, Double.NaN, Double.NaN);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            long[] cursor = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            for (int trips : List.of(2, 0)) {
                var derivative = session.run(List.of(x, point, HostValue.longs(SCALAR, 3), HostValue.longs(SCALAR, trips),
                        HostValue.longs(bounds, 1))).getFirst();
                double first = trips != 0 && splitmix(91, cursor[1] + 1) < 0 ? 2 : 0;
                assertArrayEquals(new double[]{first, 0, 0, 0}, derivative.toDoubleArray(), 0, backend);
                cursor[1] += 3;
                assertArrayEquals(cursor, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            }
        }
    }

    @Test void replaysMixedOffTargetDrawsInLexicalOrderWithoutAdvancingTheSessionAgain() throws Exception {
        var optional = new ValueType.OptionalValue(new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var predicate = OnnxTensor.BOOL.descriptor(SCALAR);
        var samples = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var yes = GraphProto.newBuilder().setName("samples")
                .addNode(node("RandomUniform", "branch_samples").addAttribute(
                        AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS).addInts(2)))
                .addOutput(valueInfo("branch_samples", samples));
        var no = GraphProto.newBuilder().setName("no_samples")
                .addInitializer(tensor("zeros", OnnxTensor.FLOAT32, Shape.of(2)).addFloatData(0).addFloatData(0))
                .addOutput(valueInfo("zeros", samples));
        var branch = node("If", "unused_branch", "branch")
                .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no));
        var graph = GraphProto.newBuilder().setName("dropout_replay_chain")
                .addInput(numberPort("x")).addInput(numberPort("point")).addInput(numberPort("ratio"))
                .addInput(numberPort("prefix")).addInput(numberPort("new_prefix"))
                .addInput(valueInfo("branch", predicate)).addInput(valueInfo("new_branch", predicate))
                .addInput(OnnxValueTypes.port("unrelated", optional))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("half", FLOAT, SCALAR).addDoubleData(0.5))
                .addNode(node("RandomUniform", "unpublished").addAttribute(
                        AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS).addInts(5)))
                .addNode(node("Mul", "scaled_prefix", "prefix", "half"))
                .addNode(node("Dropout", "unused_prefix", "x", "scaled_prefix", "training").addAttribute(integer("seed", 7)))
                .addNode(branch)
                .addNode(node("RandomNormal", "unused_normal").addAttribute(
                        AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS).addInts(3)))
                .addNode(node("Dropout", "unused_middle", "x", "ratio", "training").addAttribute(integer("seed", 11)))
                .addNode(node("Dropout", "sample", "x", "ratio", "training").addOutput("mask").addAttribute(integer("seed", 91)))
                .addNode(node("Mul", "y", "sample", "sample"))
                .addNode(gradient("y", List.of("x"), List.of("ratio", "prefix", "branch", "training"),
                        "point", "ratio", "new_prefix", "new_branch", "training"))
                .addNode(gradient("y", List.of("x"), List.of("ratio"), "x", "ratio").setOutput(0, "same"))
                .addOutput(numberPort("derivative")).addOutput(numberPort("same"))
                .addOutput(valueInfo("mask", OnnxTensor.BOOL.descriptor(SCALAR)));
        for (boolean scoped : List.of(false, true)) {
            if (scoped) {
                yes.setDocString("Typed region with a lexical optional")
                        .addNode(0, node("OptionalHasElement", "host_only", "unrelated"));
                graph.getNodeBuilder(3).getAttributeBuilder(0).setG(yes);
            }
            var source = directory.resolve("dropout-replay-chain-" + scoped + ".onnx");
            writeSource(source, graph);
            var path = directory.resolve("dropout-replay-chain-" + scoped + ".synmodel");
            Artifacts.save(path, Onnx.read(source));
            var model = Artifacts.load(path);
            var state = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
            var steps = model.program().structuredInference().orElseThrow().root().steps();
            assertTrue(draws(steps, "derivative"));
            assertFalse(draws(steps, "same"));
            for (var backend : List.of("xla", "iree"))
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    var entry = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                    var absent = OptionalValue.empty(optional.element());
                    boolean observedDifferentMasks = false;
                    long cursor = entry[1];
                    for (int step = 0; step < 8; step++) {
                        boolean takeBranch = (step & 1) == 0;
                        int forwardCount = takeBranch ? 14 : 12;
                        boolean actual = splitmix(91, cursor + forwardCount - 1) < 0;
                        boolean replacement = splitmix(91, cursor + (takeBranch ? 10 : 12)) < 0;
                        observedDifferentMasks |= actual != replacement;
                        var values = session.runValues(List.of(number(11), number(3), number(0.5), number(0.5), number(0),
                                flag(takeBranch), flag(!takeBranch), absent));
                        assertEquals(actual, ((HostValue) values.get(2)).toByteArray()[0] != 0, backend);
                        assertEquals(replacement ? 24 : 0, ((HostValue) values.get(0)).toDoubleArray()[0], 0, backend);
                        assertEquals(actual ? 88 : 0, ((HostValue) values.get(1)).toDoubleArray()[0], 0, backend);
                        cursor += forwardCount;
                        assertArrayEquals(new long[]{entry[0], cursor},
                                session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                    }
                    assertTrue(observedDifferentMasks, backend);
                    var beforeFailure = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(List.of(number(11), number(3), number(0.5), number(0.5), number(2),
                                    flag(false), flag(true), absent)), backend);
                    assertArrayEquals(beforeFailure, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
        }
    }

    @Test void replaysAHostSequenceMapBeforeAnActiveDropoutWithoutCommittingTheReplay() throws Exception {
        var vector = new ValueType.Tensor(FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown())));
        var label = new ValueType.Text(SCALAR);
        var rows = new ValueType.Sequence(vector);
        var labels = new ValueType.Sequence(label);
        var row = GraphProto.newBuilder().setName("stochastic_row").setDocString("Typed label remains in each mapped row")
                .addInput(OnnxValueTypes.port("row", vector)).addInput(OnnxValueTypes.port("label", label))
                .addNode(node("RandomUniformLike", "random_row", "row"))
                .addNode(node("Identity", "copied", "label"))
                .addOutput(OnnxValueTypes.port("random_row", vector)).addOutput(OnnxValueTypes.port("copied", label));
        var graph = GraphProto.newBuilder().setName("scoped_map_rng_replay")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("rows", rows)).addInput(OnnxValueTypes.port("new_rows", rows))
                .addInput(OnnxValueTypes.port("labels", labels)).addInput(OnnxValueTypes.port("new_labels", labels))
                .addInitializer(tensor("ratio", FLOAT, SCALAR).addDoubleData(0.5))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("SequenceMap", "unused", "rows", "labels").addOutput("unused_labels").addAttribute(body(row)))
                .addNode(node("Dropout", "sample", "x", "ratio", "training").addOutput("mask").addAttribute(integer("seed", 91)))
                .addNode(node("Mul", "y", "sample", "sample"))
                .addNode(gradient("y", List.of("x"), List.of("rows", "labels"), "point", "new_rows", "new_labels"))
                .addNode(gradient("y", List.of("x"), List.of(), "x").setOutput(0, "same"))
                .addOutput(numberPort("derivative")).addOutput(numberPort("same"))
                .addOutput(valueInfo("mask", OnnxTensor.BOOL.descriptor(SCALAR)));
        var source = directory.resolve("host-map-rng-replay.onnx");
        writeSource(source, graph);
        var artifact = directory.resolve("host-map-rng-replay.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var model = Artifacts.load(artifact);
        var state = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var noRows = SequenceValue.of(vector, List.of());
        var noLabels = SequenceValue.of(label, List.of());
        var data = SequenceValue.of(vector, List.of(HostValue.doubles(Shape.of(2), 11, 13),
                HostValue.doubles(Shape.of(0)), HostValue.doubles(Shape.of(1), 19)));
        var words = SequenceValue.of(label, List.of(word("λ"), word(""), word("猫\0")));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var entry = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            long cursor = entry[1];
            boolean diverged = false;
            for (int trial = 0; trial < 8; trial++) {
                boolean longer = (trial & 1) == 0;
                int originalCount = longer ? 3 : 0;
                boolean original = splitmix(91, cursor + originalCount) < 0;
                boolean replacement = splitmix(91, cursor + 3 - originalCount) < 0;
                diverged |= original != replacement;
                var result = session.runValues(List.of(number(11), number(3), longer ? data : noRows, longer ? noRows : data,
                        longer ? words : noLabels, longer ? noLabels : words));
                assertEquals(original, ((HostValue) result.getLast()).toByteArray()[0] != 0, backend);
                assertEquals(original ? 88 : 0, ((HostValue) result.get(1)).toDoubleArray()[0], 0, backend);
                assertEquals(replacement ? 24 : 0, ((HostValue) result.getFirst()).toDoubleArray()[0], 0, backend);
                cursor += originalCount + 1;
                var committed = new long[]{entry[0], cursor};
                assertArrayEquals(committed, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
                assertThrows(RuntimeException.class, () -> session.runValues(List.of(number(11), number(3), data, noRows, words, words)));
                assertArrayEquals(committed, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            }
            assertTrue(diverged, backend);
        }
    }

    @Test void replaysAChangedRandomPredecessorWhoseOnlyValueIsAnIndependentCut() throws Exception {
        var vector = FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var graph = GraphProto.newBuilder().setName("random_prefix_with_cut_output")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("lanes", vector)).addInput(valueInfo("new_lanes", vector))
                .addInput(valueInfo("provided", vector))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addNode(node("RandomUniformLike", "prefix", "lanes")
                        .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(7)))
                .addNode(node("RandomUniform", "draw").addAttribute(integer("dtype", FLOAT.number))
                        .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS))
                        .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(91)))
                .addNode(node("ReduceSum", "prefix_sum", "prefix").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "scale", "draw", "prefix_sum"))
                .addNode(node("Mul", "y", "x", "scale"))
                .addNode(gradient("y", List.of("x"), List.of("lanes", "prefix"), "point", "new_lanes", "provided"))
                .addNode(gradient("y", List.of("x"), List.of("prefix"), "x", "prefix").setOutput(0, "same"))
                .addOutput(numberPort("derivative")).addOutput(numberPort("same")).addOutput(numberPort("draw"))
                .addOutput(valueInfo("prefix", vector));
        var source = directory.resolve("effect-before-cut.onnx");
        writeSource(source, graph);
        var artifact = directory.resolve("effect-before-cut.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var model = Artifacts.load(artifact);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        long key = Integer.toUnsignedLong(Float.floatToRawIntBits(91));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                long cursor = entry[1];
                for (var lengths : new int[][]{{3, 0}, {0, 5}, {1, 2}}) {
                    var actual = session.runValues(List.of(number(11), number(2),
                            HostValue.doubles(Shape.of(lengths[0]), new double[lengths[0]]),
                            HostValue.doubles(Shape.of(lengths[1]), new double[lengths[1]]),
                            HostValue.doubles(Shape.of(2), -2, 9), word("")));
                    double forward = (splitmix(key, cursor + lengths[0]) >>> 11) * 0x1p-53;
                    double replacement = (splitmix(key, cursor + lengths[1]) >>> 11) * 0x1p-53;
                    double sum = 0;
                    long prefixKey = Integer.toUnsignedLong(Float.floatToRawIntBits(7));
                    for (int i = 0; i < lengths[0]; i++) sum += (splitmix(prefixKey, cursor + i) >>> 11) * 0x1p-53;
                    assertEquals(forward, ((HostValue) actual.get(2)).toDoubleArray()[0], 0, backend);
                    assertEquals(7 + replacement, ((HostValue) actual.getFirst()).toDoubleArray()[0], 1e-14, backend);
                    assertEquals(sum + forward, ((HostValue) actual.get(1)).toDoubleArray()[0], 1e-14, backend);
                    cursor += lengths[0] + 1;
                    assertArrayEquals(new long[]{entry[0], cursor}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
            }
    }

    @Test void usesRecordedBernoulliForFixedGradientDependencyAndRecomputesAtReplacementProbability() throws Exception {
        var optional = new ValueType.OptionalValue(new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var graph = GraphProto.newBuilder().setName("bernoulli_gradient")
                .addInput(numberPort("x")).addInput(numberPort("point")).addInput(numberPort("p")).addInput(numberPort("q"))
                .addInput(OnnxValueTypes.port("unrelated", optional))
                .addNode(node("Bernoulli", "sample", "p"))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "sample"))
                .addNode(gradient("y", List.of("x"), List.of("p"), "point", "q"))
                .addNode(gradient("y", List.of("x"), List.of("p"), "x", "p").setOutput(0, "same"))
                .addOutput(numberPort("derivative")).addOutput(numberPort("same")).addOutput(numberPort("sample"));
        var source = directory.resolve("bernoulli-gradient.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var state = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var absent = OptionalValue.empty(optional.element());
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                for (int i = 0; i < 2; i++) {
                    var values = session.runValues(List.of(number(11), number(3), number(i), number(1 - i), absent));
                    assertEquals(6 * (1 - i), ((HostValue) values.get(0)).toDoubleArray()[0], 0, backend);
                    assertEquals(22 * i, ((HostValue) values.get(1)).toDoubleArray()[0], 0, backend);
                    assertEquals(i, ((HostValue) values.get(2)).toDoubleArray()[0], 0, backend);
                    assertArrayEquals(new long[]{entry[0], entry[1] + i + 1},
                            session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
                var beforeFailure = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(number(11), number(3), number(1), number(-1), absent)), backend);
                assertArrayEquals(beforeFailure, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
    }

    @Test void replaysOffTargetLoopWithZeroTripsAndEarlyStopAtTheReplacementPoint() throws Exception {
        var optional = new ValueType.OptionalValue(new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var loop = GraphProto.newBuilder().setName("draw_until_stop")
                .addInput(valueInfo("i", count)).addInput(valueInfo("condition", bool)).addInput(numberPort("carry"))
                .addNode(node("RandomUniformLike", "draw_values", "template").addAttribute(integer("dtype", FLOAT.number)))
                .addNode(node("ReduceSum", "draw", "draw_values").addAttribute(integer("keepdims", 0)))
                .addNode(node("Less", "again", "i", "last"))
                .addNode(node("Add", "next", "carry", "draw"))
                .addOutput(valueInfo("again", bool)).addOutput(numberPort("next"));
        var graph = GraphProto.newBuilder().setName("loop_rng_replay")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("count", count)).addInput(valueInfo("new_count", count))
                .addInput(valueInfo("template", FLOAT.descriptor(Shape.ofDimensions(new DynamicDimension("draw_count")))))
                .addInput(valueInfo("new_template", FLOAT.descriptor(Shape.of(3))))
                .addInput(OnnxValueTypes.port("unrelated", optional))
                .addInitializer(tensor("last", OnnxTensor.INT64, SCALAR).addInt64Data(1))
                .addInitializer(tensor("ratio", FLOAT, SCALAR).addDoubleData(0.5))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Loop", "unused", "count", "training", "x").addAttribute(body(loop)))
                .addNode(node("Dropout", "sample", "x", "ratio", "training").addOutput("mask").addAttribute(integer("seed", 91)))
                .addNode(node("Mul", "y", "sample", "sample"))
                .addNode(gradient("y", List.of("x"), List.of("count", "template"), "point", "new_count", "new_template"))
                .addNode(gradient("y", List.of("x"), List.of(), "x").setOutput(0, "same"))
                .addOutput(numberPort("derivative")).addOutput(numberPort("same")).addOutput(valueInfo("mask", bool));
        var source = directory.resolve("loop-rng-replay.onnx");
        writeSource(source, graph);
        var path = directory.resolve("loop-rng-replay.synmodel");
        Artifacts.save(path, Onnx.read(source));
        var model = Artifacts.load(path);
        var state = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var absent = OptionalValue.empty(optional.element());
        var template = HostValue.doubles(Shape.of(2), 0, 0);
        var replacementTemplate = HostValue.doubles(Shape.of(3), 0, 0, 0);
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                long cursor = entry[1];
                boolean diverged = false;
                for (var lengths : new int[][]{{0, 5}, {1, 0}, {5, 1}, {0, 1}, {1, 6}, {6, 0}}) {
                    int forwardTrips = Math.min(2, lengths[0]);
                    int forwardDraws = 2 * forwardTrips;
                    int replacementDraws = 3 * Math.min(2, lengths[1]);
                    boolean forward = splitmix(91, cursor + forwardDraws) < 0;
                    boolean replacement = splitmix(91, cursor + replacementDraws) < 0;
                    diverged |= forward != replacement;
                    var result = session.runValues(List.of(number(11), number(3), HostValue.longs(SCALAR, lengths[0]),
                            HostValue.longs(SCALAR, lengths[1]), template, replacementTemplate, absent));
                    assertEquals(replacement ? 24 : 0, ((HostValue) result.get(0)).toDoubleArray()[0], 0, backend);
                    assertEquals(forward ? 88 : 0, ((HostValue) result.get(1)).toDoubleArray()[0], 0, backend);
                    assertEquals(forward, ((HostValue) result.get(2)).toByteArray()[0] != 0, backend);
                    cursor += forwardDraws + 1;
                    assertArrayEquals(new long[]{entry[0], cursor}, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
                assertTrue(diverged, backend);
            }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void replaysOnlyValidReverseScan8PrefixesBeforeAnObjectiveDraw(boolean scoped) throws Exception {
        var batch = Shape.of(2);
        var streams = Shape.of(2, 3);
        var lengths = OnnxTensor.INT64.descriptor(batch);
        var originalLengths = scoped ? lengths.withShape(Shape.ofDimensions(OnnxValueTypes.unknown())) : lengths;
        var text = new ValueType.Text(SCALAR);
        var body = GraphProto.newBuilder().setName("stochastic_reverse_step")
                .addInput(numberPort("carry")).addInput(numberPort("input"))
                .addNode(node("RandomUniform", "draw").addAttribute(integer("dtype", FLOAT.number))
                        .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS)))
                .addNode(node("Add", "updated", "carry", "input"))
                .addNode(node("Add", "next", "updated", "draw")).addOutput(numberPort("next"));
        if (scoped) {
            body.setDocString("Retain the host lexical scope when replaying the batch")
                    .addNode(0, node("Identity", "host_word", "unused_text"))
                    .addValueInfo(OnnxValueTypes.port("host_word", text));
        }
        var graph = GraphProto.newBuilder().setName("scan8_rng_replay")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("lengths", originalLengths)).addInput(valueInfo("new_lengths", lengths))
                .addInput(OnnxValueTypes.port("unused_text", text))
                .addInitializer(tensor("initial", FLOAT, batch).addDoubleData(0).addDoubleData(0))
                .addInitializer(tensor("stream", FLOAT, streams).addAllDoubleData(List.of(2d, 3d, 4d, 5d, 6d, 7d)))
                .addNode(node("Scan", "unused_scan", "lengths", "initial", "stream").addAttribute(body(body))
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS).addInts(1)))
                .addNode(node("RandomUniform", "sample").addAttribute(integer("dtype", FLOAT.number))
                        .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS))
                        .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(91f)))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "y", "square", "sample"))
                .addNode(gradient("y", List.of("x"), List.of("lengths"), "point", "new_lengths"))
                .addNode(gradient("y", List.of("x"), List.of(), "x").setOutput(0, "same"))
                .addOutput(numberPort("derivative")).addOutput(numberPort("same")).addOutput(numberPort("sample"));
        var source = directory.resolve("scan8-rng-replay.onnx");
        writeSource(source, graph, 8);
        var saved = directory.resolve("scan8-rng-replay.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var model = Artifacts.load(saved);
        var state = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        long key = Integer.toUnsignedLong(Float.floatToRawIntBits(91f));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                long cursor = entry[1];
                for (var rows : new long[][]{{0, 0, 1, 2}, {2, 0, 0, 0}, {1, 3, 3, 3}}) {
                    long used = rows[0] + rows[1];
                    double actual = (splitmix(key, cursor + used) >>> 11) * 0x1p-53;
                    double replacement = (splitmix(key, cursor + rows[2] + rows[3]) >>> 11) * 0x1p-53;
                    var result = session.runValues(List.of(number(11), number(3), HostValue.longs(batch, rows[0], rows[1]),
                            HostValue.longs(batch, rows[2], rows[3]), word("")));
                    assertEquals(6 * replacement, ((HostValue) result.get(0)).toDoubleArray()[0], 0, backend);
                    assertEquals(22 * actual, ((HostValue) result.get(1)).toDoubleArray()[0], 0, backend);
                    assertEquals(actual, ((HostValue) result.get(2)).toDoubleArray()[0], 0, backend);
                    cursor += used + 1;
                    assertArrayEquals(new long[]{entry[0], cursor}, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
                var beforeFailure = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(number(11), number(3), HostValue.longs(batch, 0, 3),
                                HostValue.longs(batch, 0, 4), word(""))), backend);
                assertArrayEquals(beforeFailure, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
    }

    @Test void differentiatesAStochasticConditionalFromItsRecordedBranchWithoutRedrawing() throws Exception {
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("sampled_square")
                .addNode(node("Dropout", "sample", "x", "ratio", "training").addAttribute(integer("seed", 91)))
                .addNode(node("Mul", "squared", "sample", "sample")).addOutput(numberPort("squared"));
        var no = GraphProto.newBuilder().setName("negative")
                .addNode(node("Neg", "negative_x", "x")).addOutput(numberPort("negative_x"));
        var graph = GraphProto.newBuilder().setName("recorded_conditional")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(numberPort("ratio")).addInput(numberPort("new_ratio"))
                .addInput(valueInfo("choose", bool)).addInput(valueInfo("new_choose", bool))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("If", "y", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addNode(gradient("y", List.of("x"), List.of("ratio", "choose"), "point", "new_ratio", "new_choose"))
                .addNode(gradient("y", List.of("x"), List.of("ratio", "choose"), "x", "ratio", "choose").setOutput(0, "same"))
                .addOutput(numberPort("y")).addOutput(numberPort("derivative")).addOutput(numberPort("same"));
        var source = directory.resolve("recorded-conditional.onnx");
        writeSource(source, graph);
        var saved = directory.resolve("recorded-conditional.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var model = Artifacts.load(saved);
        var state = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertTrue(draws(steps, "y"));
        assertTrue(draws(steps, "derivative"));
        assertFalse(draws(steps, "same"));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                long cursor = entry[1];
                for (int step = 0; step < 8; step++) {
                    boolean forward = (step & 1) == 0;
                    boolean replacement = (step & 2) == 0;
                    boolean keep = splitmix(91, cursor) < 0;
                    var result = session.runValues(List.of(number(11), number(3), number(forward ? .5 : 1),
                            number(replacement ? .5 : 1), flag(forward), flag(replacement), word("")));
                    assertEquals(forward ? (keep ? 484 : 0) : -11, ((HostValue) result.get(0)).toDoubleArray()[0], 0, backend);
                    assertEquals(replacement ? (keep ? 24 : 0) : -1, ((HostValue) result.get(1)).toDoubleArray()[0], 0, backend);
                    assertEquals(forward ? (keep ? 88 : 0) : -1, ((HostValue) result.get(2)).toDoubleArray()[0], 0, backend);
                    if (forward) cursor++;
                    assertArrayEquals(new long[]{entry[0], cursor}, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
                var beforeFailure = session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(number(11), number(3),
                        number(.5), number(1), flag(true), flag(true), word(""))), backend);
                assertArrayEquals(beforeFailure, session.snapshot().data(state.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
    }

    @Test void gradientInsideAStochasticBranchUsesItsOwnTapeAndReplacementSequence() throws Exception {
        var member = new ValueType.Tensor(FLOAT.descriptor(SCALAR));
        var rows = new ValueType.Sequence(member);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var index = OnnxTensor.INT64.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("differentiate_in_branch")
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("SequenceAt", "selected", "source", "at"))
                .addNode(node("Dropout", "drawn", "selected", "", "training").addOutput("kept").addAttribute(integer("seed", 37)))
                .addNode(node("Mul", "loss", "drawn", "drawn"))
                .addNode(gradient("loss", List.of("source"), List.of("at"), "source", "at").setOutput(0, "observed"))
                .addNode(gradient("loss", List.of("source"), List.of("at"), "replacement", "at").setOutput(0, "changed"))
                .addOutput(OnnxValueTypes.port("observed", rows)).addOutput(OnnxValueTypes.port("changed", rows))
                .addOutput(valueInfo("kept", bool));
        var no = GraphProto.newBuilder().setName("skip_draw_and_derivative")
                .addInitializer(tensor("dropped", OnnxTensor.BOOL, SCALAR).addInt32Data(0))
                .addOutput(OnnxValueTypes.port("source", rows)).addOutput(OnnxValueTypes.port("replacement", rows))
                .addOutput(valueInfo("dropped", bool));
        var graph = GraphProto.newBuilder().setName("branch_local_tape")
                .addInput(valueInfo("choose", bool)).addInput(OnnxValueTypes.port("source", rows))
                .addInput(OnnxValueTypes.port("replacement", rows)).addInput(valueInfo("at", index))
                .addNode(node("If", "same", "choose").addOutput("at_point").addOutput("mask")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addOutput(OnnxValueTypes.port("same", rows)).addOutput(OnnxValueTypes.port("at_point", rows))
                .addOutput(valueInfo("mask", bool));
        var source = directory.resolve("branch-local-gradient.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var first = SequenceValue.of(member, List.of(number(3)));
        var second = SequenceValue.of(member, List.of(number(7), number(11)));
        var empty = SequenceValue.of(member, List.of());
        var last = HostValue.longs(SCALAR, -1);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var start = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            session.runValues(List.of(flag(false), first, empty, last));
            assertArrayEquals(start, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            var outputs = session.runValues(List.of(flag(true), first, second, last));
            boolean keep = splitmix(37, start[1]) < 0;
            assertArrayEquals(new byte[]{(byte) (keep ? 1 : 0)}, ((HostValue) outputs.getLast()).toByteArray(), backend);
            assertEquals(keep ? 24 : 0, ((HostValue) ((SequenceValue) outputs.getFirst()).elements().getFirst()).toDoubleArray()[0], 0, backend);
            var gradients = ((SequenceValue) outputs.get(1)).elements();
            assertEquals(0, ((HostValue) gradients.getFirst()).toDoubleArray()[0], 0, backend);
            assertEquals(keep ? 88 : 0, ((HostValue) gradients.getLast()).toDoubleArray()[0], 0, backend);
            var committed = new long[]{start[0], start[1] + 1};
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(flag(true), first, empty, last)), backend);
            assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void gradientInALexicalBranchUsesTheEnclosingDropoutTapeAndEntry() throws Exception {
        var member = new ValueType.Tensor(FLOAT.descriptor(SCALAR));
        var rows = new ValueType.Sequence(member);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var index = OnnxTensor.INT64.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("use_enclosing_tape")
                .addNode(gradient("loss", List.of("source"), List.of("at", "labels"), "source", "at", "labels").setOutput(0, "observed"))
                .addNode(gradient("loss", List.of("source"), List.of("at", "labels"), "replacement", "at", "labels").setOutput(0, "changed"))
                .addOutput(OnnxValueTypes.port("observed", rows)).addOutput(OnnxValueTypes.port("changed", rows));
        var no = GraphProto.newBuilder().setName("return_inputs")
                .addOutput(OnnxValueTypes.port("source", rows)).addOutput(OnnxValueTypes.port("replacement", rows));
        var graph = GraphProto.newBuilder().setName("enclosing_dropout_tape")
                .addInput(valueInfo("choose", bool)).addInput(OnnxValueTypes.port("source", rows))
                .addInput(OnnxValueTypes.port("replacement", rows)).addInput(valueInfo("at", index))
                .addInput(OnnxValueTypes.port("labels", new ValueType.Text(Shape.of(2))))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("SequenceAt", "selected", "source", "at"))
                .addNode(node("Dropout", "drawn", "selected", "", "training").addOutput("kept").addAttribute(integer("seed", 37)))
                .addNode(node("Size", "size", "labels"))
                .addNode(node("Cast", "factor", "size").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "square", "drawn", "drawn"))
                .addNode(node("Mul", "loss", "square", "factor"))
                .addNode(node("If", "same", "choose").addOutput("at_point")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addOutput(OnnxValueTypes.port("same", rows)).addOutput(OnnxValueTypes.port("at_point", rows))
                .addOutput(valueInfo("kept", bool));
        var source = directory.resolve("enclosing-gradient.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var stream = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var first = SequenceValue.of(member, List.of(number(3)));
        var second = SequenceValue.of(member, List.of(number(7), number(11)));
        var empty = SequenceValue.of(member, List.of());
        var last = HostValue.longs(SCALAR, -1);
        var labels = StringTensorValue.of(Shape.of(2), List.of("a", "b"));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var start = session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var outputs = session.runValues(List.of(flag(true), first, second, last, labels));
            boolean keep = splitmix(37, start[1]) < 0;
            assertArrayEquals(new byte[]{(byte) (keep ? 1 : 0)}, ((HostValue) outputs.getLast()).toByteArray(), backend);
            assertEquals(keep ? 48 : 0, ((HostValue) ((SequenceValue) outputs.getFirst()).elements().getFirst()).toDoubleArray()[0], 0, backend);
            var changed = ((SequenceValue) outputs.get(1)).elements();
            assertEquals(0, ((HostValue) changed.getFirst()).toDoubleArray()[0], 0, backend);
            assertEquals(keep ? 176 : 0, ((HostValue) changed.getLast()).toDoubleArray()[0], 0, backend);
            assertArrayEquals(new long[]{start[0], start[1] + 1}, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            session.runValues(List.of(flag(false), first, empty, last, labels));
            var committed = new long[]{start[0], start[1] + 2};
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(flag(true), first, empty, last, labels)), backend);
            assertArrayEquals(committed, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void gradientInALexicalBranchUsesAStochasticFixedCutWithoutReopeningItsDraw() throws Exception {
        var member = new ValueType.Tensor(FLOAT.descriptor(SCALAR));
        var rows = new ValueType.Sequence(member);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var index = OnnxTensor.INT64.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("differentiate_at_fixed_draw")
                .addNode(node("SequenceAt", "selected", "source", "at"))
                .addNode(node("Mul", "square", "selected", "selected"))
                .addNode(node("Mul", "loss", "square", "coefficient"))
                .addNode(gradient("loss", List.of("source"), List.of("at", "coefficient"), "replacement", "at", "coefficient"))
                .addOutput(OnnxValueTypes.port("derivative", rows));
        var no = GraphProto.newBuilder().setName("return_point").addOutput(OnnxValueTypes.port("replacement", rows));
        var graph = GraphProto.newBuilder().setName("fixed_stochastic_capture")
                .addInput(valueInfo("choose", bool)).addInput(OnnxValueTypes.port("source", rows))
                .addInput(OnnxValueTypes.port("replacement", rows)).addInput(valueInfo("at", index)).addInput(numberPort("factor"))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Dropout", "coefficient", "factor", "", "training").addAttribute(integer("seed", 91)))
                .addNode(node("SequenceAt", "root_selected", "source", "at"))
                .addNode(node("Mul", "root_square", "root_selected", "root_selected"))
                .addNode(node("Mul", "root_loss", "root_square", "coefficient"))
                .addNode(gradient("root_loss", List.of("source"), List.of("at", "coefficient"),
                        "replacement", "at", "coefficient").setOutput(0, "root_gradient"))
                .addNode(node("If", "gradient", "choose")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addOutput(OnnxValueTypes.port("gradient", rows)).addOutput(OnnxValueTypes.port("root_gradient", rows))
                .addOutput(numberPort("coefficient"));
        var source = directory.resolve("fixed-stochastic-cut.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var stream = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var first = SequenceValue.of(member, List.of(number(3)));
        var point = SequenceValue.of(member, List.of(number(7), number(11)));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var start = session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var actual = session.runValues(List.of(flag(true), first, point, HostValue.longs(SCALAR, -1), number(5)));
            double coefficient = ((HostValue) actual.getLast()).toDoubleArray()[0];
            assertEquals(splitmix(91, start[1]) < 0 ? 10 : 0, coefficient, 0, backend);
            for (var result : actual.subList(0, 2)) {
                var derivative = ((SequenceValue) result).elements();
                assertEquals(0, ((HostValue) derivative.getFirst()).toDoubleArray()[0], 0, backend);
                assertEquals(22 * coefficient, ((HostValue) derivative.getLast()).toDoubleArray()[0], 0, backend);
            }
            assertArrayEquals(new long[]{start[0], start[1] + 1}, session.snapshot().data(stream.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void sumsStochasticLoopHistoryAndCarryAdjointsFromTheExecutedTape() throws Exception {
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var selectedScale = GraphProto.newBuilder().setName("selected_scale")
                .addNode(node("Gather", "scale", "step_scales", "scale_index")).addOutput(numberPort("scale"));
        var unusedScale = GraphProto.newBuilder().setName("unused_scale")
                .addInitializer(tensor("out_of_bounds", OnnxTensor.INT64, SCALAR).addInt64Data(7))
                .addNode(node("Gather", "invalid_scale", "step_scales", "out_of_bounds")).addOutput(numberPort("invalid_scale"));
        var loop = GraphProto.newBuilder().setName("dropout_step")
                .addInput(valueInfo("i", count)).addInput(valueInfo("active", bool)).addInput(numberPort("carry"))
                .addInitializer(tensor("enabled", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Identity", "again", "active"))
                .addNode(node("Dropout", "draw", "carry", "ratio", "training").addAttribute(integer("seed", 91)))
                .addNode(node("If", "scale", "enabled")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(selectedScale))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(unusedScale)))
                .addNode(node("Mul", "next", "draw", "scale"))
                .addNode(node("Identity", "emission", "next"))
                .addOutput(valueInfo("again", bool)).addOutput(numberPort("next")).addOutput(numberPort("emission"));
        var graph = GraphProto.newBuilder().setName("recorded_loop")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("steps", count)).addInput(valueInfo("new_steps", count))
                .addInput(valueInfo("new_scale_index", count))
                .addInput(numberPort("ratio")).addInput(numberPort("new_ratio"))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addInitializer(tensor("training", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addInitializer(tensor("zero_steps", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addInitializer(tensor("step_scales", FLOAT, Shape.of(2)).addDoubleData(1).addDoubleData(3))
                .addInitializer(tensor("scale_index", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addNode(node("Add", "limit", "steps", "zero_steps"))
                .addNode(node("Loop", "state", "limit", "training", "x").addOutput("history").addAttribute(body(loop)))
                .addNode(node("ReduceSum", "total_history", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "y", "state", "total_history"))
                .addNode(gradient("y", List.of("x"), List.of("steps", "ratio", "scale_index"),
                        "point", "new_steps", "new_ratio", "new_scale_index"))
                .addNode(gradient("y", List.of("x"), List.of("steps", "ratio", "scale_index"),
                        "x", "steps", "ratio", "scale_index").setOutput(0, "same"))
                .addOutput(numberPort("y")).addOutput(numberPort("derivative")).addOutput(numberPort("same"));
        var source = directory.resolve("recorded-loop.onnx");
        writeSource(source, graph);
        var saved = directory.resolve("recorded-loop.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var model = Artifacts.load(saved);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertTrue(draws(steps, "state"));
        assertTrue(draws(steps, "derivative"));
        assertFalse(draws(steps, "same"));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                long cursor = entry[1];
                for (var lengths : new int[][]{{0, 3}, {3, 1}, {1, 0}, {2, 2}, {2, 1}}) {
                    int forward = lengths[0], replacement = lengths[1];
                    double originalSlope = loopSlope(cursor, forward, 1);
                    var result = session.runValues(List.of(number(11), number(3), HostValue.longs(SCALAR, forward),
                            HostValue.longs(SCALAR, replacement), HostValue.longs(SCALAR, 1), number(forward == 0 ? 1 : .5),
                            number(replacement == 0 ? 1 : .5), word("")));
                    assertEquals(11 * originalSlope, ((HostValue) result.get(0)).toDoubleArray()[0], 0, backend);
                    assertEquals(loopSlope(cursor, replacement, 3), ((HostValue) result.get(1)).toDoubleArray()[0], 0, backend);
                    assertEquals(originalSlope, ((HostValue) result.get(2)).toDoubleArray()[0], 0, backend);
                    cursor += forward;
                    assertArrayEquals(new long[]{entry[0], cursor}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
                var beforeFailure = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(number(11), number(3), HostValue.longs(SCALAR, 1),
                                HostValue.longs(SCALAR, 2), HostValue.longs(SCALAR, 1), number(.5), number(1), word(""))), backend);
                assertArrayEquals(beforeFailure, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
    }

    private static double loopSlope(long cursor, int trips, double scale) {
        double carry = 1, history = 0;
        for (int i = 0; i < trips; i++) {
            carry = splitmix(91, cursor + i) < 0 ? 2 * scale * carry : 0;
            history += carry;
        }
        return carry + history;
    }

    @Test void differentiatesRecordedReverseScan8CarriesAndHistoriesWithoutPaddedDraws() throws Exception {
        var batch = Shape.of(2);
        var rows = Shape.of(2, 3);
        var values = FLOAT.descriptor(batch);
        var lengths = OnnxTensor.INT64.descriptor(batch);
        var body = GraphProto.newBuilder().setName("sampled_carry")
                .addInput(numberPort("carry")).addInput(numberPort("value"))
                .addNode(node("RandomUniform", "draw").addAttribute(integer("dtype", FLOAT.number))
                        .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS))
                        .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(91f)))
                .addNode(node("Mul", "next", "carry", "draw")).addNode(node("Identity", "emit", "next"))
                .addOutput(numberPort("next")).addOutput(numberPort("emit"));
        var graph = GraphProto.newBuilder().setName("recorded_reverse_scan")
                .addInput(valueInfo("x", values)).addInput(valueInfo("point", values))
                .addInput(valueInfo("lengths", lengths)).addInput(valueInfo("new_lengths", lengths))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addInitializer(tensor("stream", FLOAT, rows).addAllDoubleData(List.of(1d, 2d, 3d, 4d, 5d, 6d)))
                .addNode(node("Scan", "last", "lengths", "x", "stream").addOutput("history").addAttribute(body(body))
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS).addInts(1)))
                .addNode(node("ReduceSum", "total_last", "last").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "total_history", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "y", "total_last", "total_history"))
                .addNode(gradient("y", List.of("x"), List.of("lengths"), "point", "new_lengths"))
                .addNode(gradient("y", List.of("x"), List.of("lengths"), "x", "lengths").setOutput(0, "same"))
                .addOutput(numberPort("y")).addOutput(valueInfo("derivative", values)).addOutput(valueInfo("same", values));
        var source = directory.resolve("recorded-reverse-scan.onnx");
        writeSource(source, graph, 8);
        var saved = directory.resolve("recorded-reverse-scan.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var model = Artifacts.load(saved);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertTrue(draws(steps, "last"));
        assertTrue(draws(steps, "derivative"));
        assertFalse(draws(steps, "same"));
        var x = HostValue.doubles(batch, 11, 7);
        var point = HostValue.doubles(batch, 3, 5);
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                long cursor = entry[1];
                for (var counts : new long[][]{{0, 0, 1, 2}, {2, 0, 0, 0}, {1, 3, 3, 3}}) {
                    var forward = scanSlopes(cursor, counts[0], counts[1]);
                    var replacement = scanSlopes(cursor, counts[2], counts[3]);
                    var result = session.runValues(List.of(x, point, HostValue.longs(batch, counts[0], counts[1]),
                            HostValue.longs(batch, counts[2], counts[3]), word("")));
                    assertEquals(11 * forward[0] + 7 * forward[1], ((HostValue) result.get(0)).toDoubleArray()[0], 1e-13, backend);
                    assertArrayEquals(replacement, ((HostValue) result.get(1)).toDoubleArray(), 1e-14, backend);
                    assertArrayEquals(forward, ((HostValue) result.get(2)).toDoubleArray(), 1e-14, backend);
                    cursor += counts[0] + counts[1];
                    assertArrayEquals(new long[]{entry[0], cursor}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
                var beforeFailure = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(x, point, HostValue.longs(batch, 0, 3), HostValue.longs(batch, 4, 1), word(""))), backend);
                assertArrayEquals(beforeFailure, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            }
    }

    @Test void differentiatesADirectedModernScanAtADifferentStreamLength() throws Exception {
        var stream = FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()));
        var body = GraphProto.newBuilder().setName("sampled_time_step")
                .addInput(numberPort("carry")).addInput(numberPort("input"))
                .addNode(node("RandomUniform", "draw").addAttribute(integer("dtype", FLOAT.number))
                        .addAttribute(AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS))
                        .addAttribute(AttributeProto.newBuilder().setName("seed").setType(AttributeType.FLOAT).setF(91f)))
                .addNode(node("Mul", "scaled", "carry", "draw"))
                .addNode(node("Add", "next", "scaled", "input")).addNode(node("Identity", "emit", "next"))
                .addOutput(numberPort("next")).addOutput(numberPort("emit"));
        var graph = GraphProto.newBuilder().setName("recorded_time_scan")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("stream", stream)).addInput(valueInfo("new_stream", stream))
                .addInput(OnnxValueTypes.port("unrelated", new ValueType.Text(SCALAR)))
                .addNode(node("Scan", "last", "x", "stream").addOutput("history").addAttribute(body(body))
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_input_directions").setType(AttributeType.INTS).addInts(1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_output_directions").setType(AttributeType.INTS).addInts(1)))
                .addNode(node("ReduceSum", "total_history", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "y", "last", "total_history"))
                .addNode(gradient("y", List.of("x"), List.of("stream"), "point", "new_stream"))
                .addNode(gradient("y", List.of("x"), List.of("stream"), "x", "stream").setOutput(0, "same"))
                .addOutput(valueInfo("history", stream)).addOutput(numberPort("derivative")).addOutput(numberPort("same"));
        var source = directory.resolve("recorded-modern-scan.onnx");
        writeSource(source, graph);
        var model = Onnx.read(source);
        var rng = model.state().schema().entries().stream().filter(slot -> slot.role() == StateRole.RNG).findFirst().orElseThrow();
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertTrue(draws(steps, "history"));
        assertTrue(draws(steps, "derivative"));
        assertFalse(draws(steps, "same"));
        long key = Integer.toUnsignedLong(Float.floatToRawIntBits(91f));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var entry = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
                long cursor = entry[1];
                for (var lengths : new int[][]{{3, 0}, {0, 2}, {1, 3}}) {
                    double[] forward = new double[lengths[0]], replacement = new double[lengths[1]];
                    var expected = new double[forward.length];
                    double carry = 11;
                    for (int i = expected.length - 1; i >= 0; i--) {
                        forward[i] = i + 2;
                        carry = carry * ((splitmix(key, cursor + (expected.length - 1 - i)) >>> 11) * 0x1p-53) + forward[i];
                        expected[i] = carry;
                    }
                    var result = session.runValues(List.of(number(11), number(3),
                            HostValue.doubles(Shape.of(forward.length), forward),
                            HostValue.doubles(Shape.of(replacement.length), replacement), word("")));
                    assertArrayEquals(expected, ((HostValue) result.get(0)).toDoubleArray(), 1e-13, backend);
                    assertEquals(scanSlopes(cursor, replacement.length, 0)[0], ((HostValue) result.get(1)).toDoubleArray()[0], 1e-14, backend);
                    assertEquals(scanSlopes(cursor, forward.length, 0)[0], ((HostValue) result.get(2)).toDoubleArray()[0], 1e-14, backend);
                    cursor += forward.length;
                    assertArrayEquals(new long[]{entry[0], cursor}, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
                }
            }
    }

    private static double[] scanSlopes(long cursor, long first, long second) {
        long key = Integer.toUnsignedLong(Float.floatToRawIntBits(91f));
        var result = new double[2];
        for (int row = 0; row < result.length; row++) {
            double carry = 1, history = 0;
            for (long i = 0; i < (row == 0 ? first : second); i++) {
                carry *= (splitmix(key, cursor++) >>> 11) * 0x1p-53;
                history += carry;
            }
            result[row] = carry + history;
        }
        return result;
    }

    private static HostValue flag(boolean value) {
        return HostValue.copyOf(OnnxTensor.BOOL.descriptor(SCALAR), new byte[]{(byte) (value ? 1 : 0)});
    }

    static boolean draws(List<StructuredGraph.Step> steps, String output) {
        return draws(steps.stream().filter(step -> step.outputs().stream().anyMatch(port -> port.name().equals(output)))
                .findFirst().orElseThrow());
    }

    private static boolean draws(StructuredGraph.Block block) {
        return block.steps().stream().anyMatch(OnnxStructuredGradientTest::draws);
    }

    static boolean draws(StructuredGraph.Step step) {
        return switch (step) {
            case StructuredGraph.Annotated annotated -> draws(annotated.operation());
            case StructuredGraph.Kernel kernel -> draws(kernel.graph().graph().graph());
            case StructuredGraph.Scan scan -> draws(scan.body());
            case StructuredGraph.Loop loop -> draws(loop.body());
            case StructuredGraph.If branch -> draws(branch.whenTrue()) || draws(branch.whenFalse());
            case StructuredGraph.SequenceMap map -> draws(map.body());
            case StructuredGraph.Builtin _, StructuredGraph.ValueConstant _, StructuredGraph.StoredInput _,
                    StructuredGraph.ValueOperation _ -> false;
        };
    }

    private static boolean draws(Graph graph) {
        var pending = new ArrayDeque<Graph>();
        pending.add(graph);
        while (!pending.isEmpty()) for (var node : pending.removeLast().nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof StructuredOperation.DropoutWithMode
                        || p.operation() instanceof StructuredOperation.Dropout
                        || p.operation() instanceof StructuredOperation.RandomDraw
                        || p.operation() instanceof StructuredOperation.RandomUniform
                        || p.operation() instanceof StructuredOperation.RandomNormal -> { return true; }
                case GraphOperation.Scan scan -> pending.add(scan.body().graph());
                case GraphOperation.RuntimeLoop loop -> pending.add(loop.body().graph());
                case GraphOperation.RuntimeIf branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
                case GraphOperation.If branch -> { pending.add(branch.whenTrue().graph()); pending.add(branch.whenFalse().graph()); }
                default -> { }
            }
        }
        return false;
    }

    static long splitmix(long key, long position) {
        long word = key + 0x9e3779b97f4a7c15L * (position + 1);
        word = (word ^ (word >>> 30)) * 0xbf58476d1ce4e5b9L;
        word = (word ^ (word >>> 27)) * 0x94d049bb133111ebL;
        return word ^ (word >>> 31);
    }

    @Test void complexCaptureChangesARealGradientThroughNonZero() throws Exception {
        var complex = new ValueType.Complex(ValueType.ComplexPrecision.COMPLEX64, Shape.of(2));
        var graph = GraphProto.newBuilder().setName("complex_capture_gradient")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("z", complex)).addInput(OnnxValueTypes.port("z_eval", complex))
                .addNode(node("NonZero", "positions", "z"))
                .addNode(node("Size", "size", "positions"))
                .addNode(node("Cast", "factor", "size").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "xx", "x", "x")).addNode(node("Mul", "y", "xx", "factor"))
                .addNode(gradient("y", List.of("x"), List.of("z"), "point", "z_eval"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(new Example(List.of(number(1), number(3), complex(0, 0, 0, 0), complex(0, 4, -2, 0)), 12)));
    }

    @Test void routesDerivativesThroughAUniformSequenceAndPresentOptional() throws Exception {
        var graph = GraphProto.newBuilder().setName("gradient_sequence_routing")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(valueInfo("index", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInitializer(tensor("offset", FLOAT, SCALAR).addDoubleData(7))
                .addNode(node("SequenceConstruct", "choices", "x", "offset"))
                .addNode(node("SequenceAt", "selected", "choices", "index"))
                .addNode(node("Optional", "present", "selected"))
                .addNode(node("OptionalGetElement", "value", "present"))
                .addNode(node("Mul", "target", "value", "value"))
                .addNode(gradient("target", List.of("x"), List.of("index"), "point", "index"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(new Example(List.of(number(99), number(-4), HostValue.longs(SCALAR, -2)), -8),
                new Example(List.of(number(99), number(-4), HostValue.longs(SCALAR, -1)), 0)));
    }

    @Test void differentiatesLoopThroughOptionalBodyAndPrunesUnrelatedStructuredCarry() throws Exception {
        var text = new ValueType.Text(SCALAR);
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var square = GraphProto.newBuilder().setName("scaled_square")
                .addNode(node("Gather", "factor", "x", "coefficient_index"))
                .addNode(node("Mul", "squared", "value", "value"))
                .addNode(node("Mul", "scaled", "factor", "squared"))
                .addOutput(numberPort("scaled"));
        var unchanged = GraphProto.newBuilder().setName("unchanged")
                .addNode(node("Identity", "forwarded", "value")).addOutput(numberPort("forwarded"));
        var body = GraphProto.newBuilder().setName("squaring")
                .addInput(valueInfo("iteration", count)).addInput(valueInfo("condition", flag))
                .addInput(numberPort("state")).addInput(OnnxValueTypes.port("label_carry", text))
                .addInitializer(tensor("coefficient_index", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addSparseInitializer(SparseTensorProto.newBuilder().addDims(1)
                        .setValues(tensor("x", FLOAT, Shape.of(1)).addDoubleData(3))
                        .setIndices(tensor("", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0)))
                .addNode(node("Optional", "boxed", "state")).addNode(node("OptionalGetElement", "value", "boxed"))
                .addNode(node("If", "next", "condition")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(square))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(unchanged)))
                .addOutput(valueInfo("condition", flag)).addOutput(numberPort("next"))
                .addOutput(OnnxValueTypes.port("label_carry", text));
        var graph = GraphProto.newBuilder().setName("structured_loop_gradient")
                .addInput(numberPort("x")).addInput(numberPort("point")).addInput(valueInfo("steps", count))
                .addInput(OnnxValueTypes.port("label", text))
                .addNode(node("Loop", "y", "steps", "", "x", "label").addOutput("last_label")
                        .addAttribute(body(body)))
                .addNode(gradient("y", List.of("x"), List.of("steps", "label"), "point", "steps", "label"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 2), word("carry")), 864),
                new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 0), word("carry")), 1)));
    }

    @Test void differentiatesReversedScanHistoriesInAStructuredModel() throws Exception {
        var text = new ValueType.Text(SCALAR);
        var time = Shape.of(3);
        var emission = FLOAT.descriptor(Shape.of(1));
        var history = FLOAT.descriptor(Shape.of(1, 3));
        var body = GraphProto.newBuilder().setName("scan_product")
                .addInput(numberPort("state")).addInput(OnnxValueTypes.port("tag", text)).addInput(numberPort("sample"))
                .addInitializer(tensor("sample_axis", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addNode(node("Optional", "boxed", "sample")).addNode(node("OptionalGetElement", "value", "boxed"))
                .addNode(node("Mul", "next", "state", "value"))
                .addNode(node("Unsqueeze", "emission", "state", "sample_axis"))
                .addOutput(numberPort("next")).addOutput(OnnxValueTypes.port("tag", text)).addOutput(numberPort("sample"))
                .addOutput(valueInfo("emission", emission));
        var graph = GraphProto.newBuilder().setName("structured_scan_gradient")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInput(OnnxValueTypes.port("label", text))
                .addInput(valueInfo("stream", FLOAT.descriptor(time))).addInput(valueInfo("replacement", FLOAT.descriptor(time)))
                .addInitializer(tensor("first_index", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addValueInfo(valueInfo("history", history))
                .addNode(node("Scan", "final_state", "x", "label", "stream").addOutput("final_label")
                        .addOutput("unused_history").addOutput("history")
                        .addAttribute(body(body)).addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_input_directions").setType(AttributeType.INTS).addInts(1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_output_axes").setType(AttributeType.INTS).addInts(0).addInts(1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_output_directions").setType(AttributeType.INTS).addInts(0).addInts(1)))
                .addNode(node("Gather", "first", "history", "first_index").addAttribute(integer("axis", 1)))
                .addNode(node("ReduceSum", "y", "first").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("y", List.of("x"), List.of("stream", "label"), "point", "replacement", "label"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(new Example(List.of(number(5), number(2), word("scan"),
                HostValue.doubles(time, 7, 8, 9), HostValue.doubles(time, Double.NaN, 3, 4)), 12)));
    }

    @Test void differentiatesAnOptionalCarriedAcrossLoopIterations() throws Exception {
        var numberType = new ValueType.Tensor(FLOAT.descriptor(SCALAR));
        var optional = new ValueType.OptionalValue(numberType);
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var body = GraphProto.newBuilder().setName("optional_carry")
                .addInput(valueInfo("iteration", count)).addInput(valueInfo("condition", flag))
                .addInput(OnnxValueTypes.port("state", optional))
                .addNode(node("OptionalHasElement", "present", "state"))
                .addNode(node("OptionalGetElement", "member", "state"))
                .addNode(node("Mul", "product", "member", "x"))
                .addNode(node("Optional", "next", "product"))
                .addOutput(valueInfo("present", flag)).addOutput(OnnxValueTypes.port("next", optional));
        var graph = GraphProto.newBuilder().setName("gradient_of_optional_carry")
                .addInput(numberPort("x")).addInput(numberPort("point")).addInput(valueInfo("steps", count))
                .addInitializer(tensor("yes", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Optional", "initial", "x"))
                .addNode(node("Loop", "last", "steps", "yes", "initial").addAttribute(body(body)))
                .addNode(node("OptionalGetElement", "y", "last"))
                .addNode(gradient("y", List.of("x"), List.of("steps"), "point", "steps"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 3)), 32),
                new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 0)), 1)));
    }

    @Test void differentiatesAnOuterOptionalLoopFromAChosenInnerBranch() throws Exception {
        var optional = new ValueType.OptionalValue(new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var weighted = GraphProto.newBuilder().setName("weight_from_nested_scope")
                .addInitializer(tensor("weight", OnnxTensor.UINT8, SCALAR).addInt32Data(3))
                .addNode(node("Optional", "boxed_weight", "weight"))
                .addNode(node("OptionalGetElement", "weight_value", "boxed_weight"))
                .addNode(node("Cast", "coefficient", "weight_value").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Mul", "weighted_x", "x", "coefficient")).addOutput(numberPort("weighted_x"));
        var passthrough = GraphProto.newBuilder().setName("unweighted")
                .addNode(node("Identity", "original", "x")).addOutput(numberPort("original"));
        var body = GraphProto.newBuilder().setName("multiply_with_private_coefficient")
                .addInput(valueInfo("iteration", count)).addInput(valueInfo("condition", flag))
                .addInput(OnnxValueTypes.port("state", optional))
                .addInitializer(tensor("axis", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addNode(node("Unsqueeze", "one_flag", "condition", "axis"))
                .addNode(node("If", "factor", "one_flag")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(weighted))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(passthrough)))
                .addNode(node("OptionalGetElement", "member", "state"))
                .addNode(node("Mul", "product", "member", "factor"))
                .addNode(node("Optional", "next", "product"))
                .addOutput(valueInfo("condition", flag)).addOutput(OnnxValueTypes.port("next", optional));
        var yes = GraphProto.newBuilder().setName("differentiate_outer_loop")
                .addNode(gradient("y", List.of("x"), List.of("steps"), "point", "steps"))
                .addOutput(numberPort("derivative"));
        var no = GraphProto.newBuilder().setName("keep_original_input")
                .addNode(node("Identity", "unchanged", "x")).addOutput(numberPort("unchanged"));
        var graph = GraphProto.newBuilder().setName("gradient_in_a_lexical_child")
                .addInput(numberPort("x")).addInput(numberPort("point")).addInput(valueInfo("steps", count))
                .addInput(valueInfo("active", flag))
                .addInitializer(tensor("yes", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Optional", "initial", "x"))
                .addNode(node("Loop", "last", "steps", "yes", "initial").addAttribute(body(body)))
                .addNode(node("OptionalGetElement", "y", "last"))
                .addNode(node("If", "result", "active")
                        .addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH).setG(yes))
                        .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(no)))
                .addOutput(numberPort("result"));
        var enabled = HostValue.copyOf(flag, new byte[]{1});
        var disabled = HostValue.copyOf(flag, new byte[]{0});
        bothCpus(graph, List.of(new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 2), enabled), 108),
                new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 0), enabled), 1),
                new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 2), disabled), 5)));
    }

    @Test void differentiatesSelectedElementOfAnAppendOnlyLoopCarry() throws Exception {
        var sequence = new ValueType.Sequence(new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var count = OnnxTensor.INT64.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var body = GraphProto.newBuilder().setName("append_product")
                .addInput(valueInfo("iteration", count)).addInput(valueInfo("condition", flag))
                .addInput(numberPort("state")).addInput(OnnxValueTypes.port("previous", sequence))
                .addNode(node("Mul", "power", "state", "x"))
                .addNode(node("SequenceInsert", "updated", "previous", "power"))
                .addOutput(valueInfo("condition", flag)).addOutput(numberPort("power"))
                .addOutput(OnnxValueTypes.port("updated", sequence));
        var graph = GraphProto.newBuilder().setName("gradient_of_append_loop")
                .addInput(numberPort("x")).addInput(numberPort("point")).addInput(valueInfo("steps", count))
                .addInput(valueInfo("position", count)).addInput(valueInfo("selected", count))
                .addNode(node("SequenceEmpty", "empty").addAttribute(integer("dtype", FLOAT.number)))
                .addNode(node("Loop", "final", "steps", "", "x", "empty").addOutput("history").addAttribute(body(body)))
                .addNode(node("SequenceAt", "y", "history", "position"))
                .addNode(gradient("y", List.of("x"), List.of("steps", "position"), "point", "steps", "selected"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, new Onnx.ExportOptions(true, false), List.of(new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 3),
                        HostValue.longs(SCALAR, 0), HostValue.longs(SCALAR, -1)), 32),
                new Example(List.of(number(5), number(2), HostValue.longs(SCALAR, 2),
                        HostValue.longs(SCALAR, 1), HostValue.longs(SCALAR, 0)), 4)));
    }

    @Test void sumsBroadcastContributionsFromEveryScanIteration() throws Exception {
        var shape = Shape.of(2);
        var vector = FLOAT.descriptor(shape);
        var body = GraphProto.newBuilder().setName("broadcast_step")
                .addInput(valueInfo("state", vector)).addInput(numberPort("sample"))
                .addNode(node("Optional", "boxed", "x")).addNode(node("OptionalGetElement", "factor", "boxed"))
                .addNode(node("Mul", "next", "state", "factor")).addOutput(valueInfo("next", vector));
        var graph = GraphProto.newBuilder().setName("gradient_of_scan_broadcast")
                .addInput(numberPort("x")).addInput(numberPort("point"))
                .addInitializer(tensor("initial", FLOAT, shape).addDoubleData(1).addDoubleData(3))
                .addInitializer(tensor("stream", FLOAT, shape).addDoubleData(0).addDoubleData(0))
                .addNode(node("Scan", "finished", "initial", "stream").addAttribute(body(body))
                        .addAttribute(integer("num_scan_inputs", 1)))
                .addNode(node("ReduceSum", "y", "finished").addAttribute(integer("keepdims", 0)))
                .addNode(gradient("y", List.of("x"), List.of(), "point"))
                .addOutput(numberPort("derivative"));
        bothCpus(graph, List.of(new Example(List.of(number(5), number(2)), 16)));
    }

    private static AttributeProto.Builder body(GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(graph);
    }

    private record Example(List<Value> inputs, double derivative) {}

    private void bothCpus(GraphProto.Builder graph, List<Example> examples) throws Exception {
        bothCpus(graph, Onnx.ExportOptions.DEFAULT, examples);
    }

    private void bothCpus(GraphProto.Builder graph, Onnx.ExportOptions options, List<Example> examples) throws Exception {
        bothCpus(graph, options, 19, examples);
    }

    private void bothCpus(GraphProto.Builder graph, Onnx.ExportOptions options, int opset, List<Example> examples) throws Exception {
        var source = directory.resolve("source.onnx");
        writeSource(source, graph, opset);
        bothCpus(source, options, examples);
    }

    private ModelArtifact reopen(Path source) throws IOException {
        var artifact = directory.resolve("gradient.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        return Artifacts.load(artifact);
    }

    private void bothCpusWithUnrankedInput(GraphProto.Builder graph, int opset, String port,
                                           List<Example> examples) throws Exception {
        var source = directory.resolve("source.onnx");
        writeSource(source, graph, opset);
        var model = reopen(source);
        var target = directory.resolve("exported.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(target, model));
        assertTrue(refusal.getMessage().contains("input " + port + " requires a declared rank"), refusal::getMessage);
        assertFalse(Files.exists(target));
        verifyOnBothCpus(List.of(model), examples);
    }

    private void bothCpus(Path source, Onnx.ExportOptions options, List<Example> examples) throws Exception {
        var nativeModel = reopen(source);
        var reexported = directory.resolve("exported.onnx");
        Onnx.write(reexported, nativeModel, Onnx.WeightStorage.AUTO, options);
        verifyOnBothCpus(List.of(nativeModel, Onnx.read(reexported)), examples);
    }

    private static void verifyOnBothCpus(List<ModelArtifact> variants, List<Example> examples) throws Exception {
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (var model : variants) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        for (var example : examples) {
                            var result = (HostValue) session.runValues(example.inputs()).getFirst();
                            assertEquals(example.derivative(), result.toDoubleArray()[0], 0d, backend);
                        }
                    }
                }
            }
        }
    }

    private static void writeSource(Path path, GraphProto.Builder graph) throws IOException {
        writeSource(path, graph, 19);
    }

    private static void writeSource(Path path, GraphProto.Builder graph, int opset) throws IOException {
        Files.write(path, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
    }

    private static NodeProto.Builder gradient(String target, List<String> xs, List<String> zs, String... point) {
        return NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient").addAllInput(List.of(point))
                .addOutput("derivative").addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8(target)))
                .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                        .addAllStrings(xs.stream().map(ByteString::copyFromUtf8).toList()))
                .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                        .addAllStrings(zs.stream().map(ByteString::copyFromUtf8).toList()));
    }

    private static io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto.Builder numberPort(String name) {
        return valueInfo(name, FLOAT.descriptor(SCALAR));
    }
    private static HostValue number(double value) { return HostValue.doubles(SCALAR, value); }
    private static StringTensorValue word(String value) { return StringTensorValue.of(SCALAR, List.of(value)); }
    private static ComplexTensorValue complex(float... lanes) {
        return ComplexTensorValue.of(ValueType.ComplexPrecision.COMPLEX64, Shape.of(2), HostValue.floats(Shape.of(4), lanes));
    }
}
