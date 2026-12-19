package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.InferenceSession;
import io.github.pho001.synaptik.execution.OptionalValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;
import java.util.function.Consumer;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxStructuredGradientTest.splitmix;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxRuntimeSequenceGradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape VARIABLE = Shape.ofDimensions(OnnxValueTypes.unknown());
    private static final ValueType.Tensor RAGGED = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.unranked()));
    private static final ValueType.Sequence SEQUENCE = new ValueType.Sequence(RAGGED);
    @TempDir Path directory;

    @Test void directlySelectsAMemberJacobianAtTheReplacementSequenceAndIndex() throws Exception {
        var i64 = OnnxTensor.INT64.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("sequence_selection_jacobian")
                .addInput(OnnxValueTypes.port("source", SEQUENCE)).addInput(OnnxValueTypes.port("point", SEQUENCE))
                .addInput(valueInfo("index", i64)).addInput(valueInfo("at", i64))
                .addInitializer(OnnxQuantizedTest.tensor("first", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addNode(node("SequenceAt", "loss", "source", "index"))
                .addNode(gradient(List.of("source"), List.of("index"), List.of("gradient"), "point", "at"))
                .addNode(node("SequenceAt", "head", "source", "first"))
                .addNode(gradientOf("head", List.of("source"), List.of(), List.of("head_gradient"), "point"))
                .addOutput(OnnxValueTypes.port("gradient", SEQUENCE))
                .addOutput(OnnxValueTypes.port("head_gradient", SEQUENCE));
        eachCpu(graph, session -> {
            var source = sequence(RAGGED, floats(SCALAR, 98));
            var sample = sequence(RAGGED, floats(SCALAR, 5), floats(Shape.of(2), 7, 3));
            var inputs = List.<Value>of(source, sample, index(0), index(-1));
            var result = session.runValues(inputs);
            gradients(result.getFirst(), floats(Shape.of(2), 0, 0), floats(Shape.of(2, 2), 1, 0, 0, 1));
            gradients(result.getLast(), floats(SCALAR, 1), floats(Shape.of(2), 0, 0));
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(source, sample, index(0), index(-3))));
            gradients(session.runValues(List.of(source, sample, index(0), index(0))).getFirst(),
                    floats(SCALAR, 1), floats(Shape.of(2), 0, 0));
        });
    }

    @Test void selectsAcrossRuntimeMembershipAfterInsertAndErase() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_sequence_edits")
                .addInput(OnnxValueTypes.port("source", SEQUENCE)).addInput(OnnxValueTypes.port("point", SEQUENCE))
                .addInput(valueInfo("extra", OnnxTensor.FLOAT32.descriptor(Shape.of(2))));
        for (var name : List.of("insert", "erase", "select", "at"))
            graph.addInput(valueInfo(name, OnnxTensor.INT64.descriptor(SCALAR)));
        graph.addNode(node("Sqrt", "inserted", "extra"))
                .addNode(node("SequenceInsert", "added", "source", "inserted", "insert"))
                .addNode(node("SequenceErase", "edited", "added", "erase"))
                .addNode(node("SequenceAt", "selected", "edited", "select"));
        squaredLoss(graph, "selected");
        graph.addNode(gradient(List.of("source", "extra"), List.of("insert", "erase", "select"),
                        List.of("d_sequence", "d_extra"), "point", "extra", "insert", "erase", "at"))
                .addOutput(OnnxValueTypes.port("d_sequence", SEQUENCE))
                .addOutput(valueInfo("d_extra", OnnxTensor.FLOAT32.descriptor(Shape.of(2))));
        var original = sequence(RAGGED, floats(SCALAR, 2), floats(Shape.of(2), 3, 4));
        var first = sequence(RAGGED, floats(SCALAR, 5), floats(Shape.of(1, 2), 7, 11), floats(Shape.of(3), 13, 17, 19));
        var extra = floats(Shape.of(2), 4, 9);
        eachCpu(graph, session -> {
            var result = session.runValues(List.of(original, first, floats(Shape.of(2), -4, -9),
                    index(-1), index(0), index(0), index(0)));
            gradients(result.get(0), floats(SCALAR, 0), floats(Shape.of(1, 2), 14, 22), floats(Shape.of(3), 0, 0, 0));
            verify(result.get(1), floats(Shape.of(2), 0, 0));
            var second = sequence(RAGGED, floats(SCALAR, 9));
            result = session.runValues(List.of(original, second, extra, index(1), index(0), index(0), index(-1)));
            gradients(result.get(0), floats(SCALAR, 0));
            verify(result.get(1), floats(Shape.of(2), 1, 1));
            var failure = assertThrows(IllegalArgumentException.class, () -> session.runValues(
                    List.of(original, second, extra, index(1), index(0), index(0), index(-2))));
            assertTrue(failure.getMessage().contains("SequenceAt position is out of bounds"), failure::getMessage);
            var invalidInsert = assertThrows(IllegalArgumentException.class, () -> session.runValues(
                    List.of(original, second, extra, index(-2), index(0), index(0), index(0))));
            assertTrue(invalidInsert.getMessage().contains("SequenceInsert position is out of bounds"), invalidInsert::getMessage);
            var invalidErase = assertThrows(IllegalArgumentException.class, () -> session.runValues(
                    List.of(original, second, extra, index(1), index(2), index(0), index(0))));
            assertTrue(invalidErase.getMessage().contains("SequenceErase position is out of bounds"), invalidErase::getMessage);
        });
    }

    @Test void differentiatesConcatenatedRuntimeSplitAfterRemovingOneChunk() throws Exception {
        var graph = GraphProto.newBuilder().setName("runtime_split_gradient")
                .addInput(valueInfo("data", OnnxTensor.FLOAT32.descriptor(VARIABLE)))
                .addInput(valueInfo("parts", OnnxTensor.INT64.descriptor(VARIABLE)))
                .addInput(valueInfo("remove", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("SplitToSequence", "chunks", "data", "parts"))
                .addNode(node("SequenceErase", "kept", "chunks", "remove"))
                .addNode(node("ConcatFromSequence", "joined", "kept").addAttribute(integer("axis", 0)));
        squaredLoss(graph, "joined");
        graph.addNode(gradient(List.of("data"), List.of("parts", "remove"), List.of("derivative"), "data", "parts", "remove"))
                .addOutput(valueInfo("derivative", OnnxTensor.FLOAT32.descriptor(VARIABLE)));
        eachCpu(graph, session -> {
            verify(session.runValues(List.of(floats(Shape.of(4), 3, 5, 7, 11), HostValue.longs(Shape.of(3), 1, 2, 1), index(1))).getFirst(),
                    floats(Shape.of(4), 6, 0, 0, 22));
            verify(session.runValues(List.of(floats(Shape.of(5), 1, 3, 5, 7, 9), HostValue.longs(Shape.of(2), 2, 3), index(-1))).getFirst(),
                    floats(Shape.of(5), 2, 6, 0, 0, 0));
        });
    }

    @Test void foldedIntegerDivisionUsesTheDivisorAtTheGradientPoint() throws Exception {
        var f32 = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var member = new ValueType.Tensor(f32);
        var sequence = new ValueType.Sequence(member);
        var graph = GraphProto.newBuilder().setName("replacement_divisor")
                .addInput(OnnxValueTypes.port("source", sequence))
                .addInput(valueInfo("point", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInitializer(OnnxQuantizedTest.tensor("first", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addInitializer(OnnxQuantizedTest.tensor("nine", OnnxTensor.INT64, SCALAR).addInt64Data(9))
                .addInitializer(OnnxQuantizedTest.tensor("divisor", OnnxTensor.INT64, SCALAR).addInt64Data(3))
                .addNode(node("SequenceAt", "sample", "source", "first"))
                .addNode(node("Div", "quotient", "nine", "divisor"))
                .addNode(node("Cast", "gain", "quotient").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("Mul", "loss", "sample", "gain"))
                .addNode(gradient(List.of("source"), List.of("divisor"), List.of("d_source"), "source", "point"))
                .addOutput(valueInfo("loss", f32))
                .addOutput(OnnxValueTypes.port("d_source", sequence));
        eachCpu(graph, session -> {
            var source = sequence(member, floats(SCALAR, 2), floats(SCALAR, 5));
            for (long divisor : new long[]{4, -4}) {
                var result = session.runValues(List.of(source, index(divisor)));
                verify(result.getFirst(), floats(SCALAR, 6));
                gradients(result.getLast(), floats(SCALAR, 9 / divisor), floats(SCALAR, 0));
            }
        });
    }

    @Test void routesConcatenationAcrossSourcesAndKeepsAnEmptySequenceGradient() throws Exception {
        var matrix = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(
                new io.github.pho001.synaptik.tensor.shape.StaticDimension(2), OnnxValueTypes.unknown())));
        var matrices = new ValueType.Sequence(matrix);
        var extra = floats(Shape.of(2, 1), 7, 11);
        var graph = GraphProto.newBuilder().setName("runtime_concat_multiple_sources")
                .addInput(OnnxValueTypes.port("source", matrices))
                .addInput(valueInfo("extra", extra.descriptor()))
                .addInput(valueInfo("insert", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("weight", matrix))
                .addNode(node("SequenceInsert", "inserted", "source", "extra", "insert"))
                .addNode(node("ConcatFromSequence", "joined", "inserted").addAttribute(integer("axis", 1)))
                .addNode(node("Mul", "weighted", "joined", "weight"))
                .addNode(node("ReduceSum", "loss", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source", "extra"), List.of("insert", "weight"), List.of("d_source", "d_extra"),
                        "source", "extra", "insert", "weight"))
                .addOutput(OnnxValueTypes.port("d_source", matrices)).addOutput(valueInfo("d_extra", extra.descriptor()));
        eachCpu(graph, session -> {
            var source = sequence(matrix, floats(Shape.of(2, 1), -3, -5), floats(Shape.of(2, 2), 13, 17, 19, 23));
            var result = session.runValues(List.of(source, extra, index(-1), floats(Shape.of(2, 4), 1, 2, 3, 4, 5, 6, 7, 8)));
            gradients(result.get(0), floats(Shape.of(2, 1), 1, 5), floats(Shape.of(2, 2), 3, 4, 7, 8));
            verify(result.get(1), floats(Shape.of(2, 1), 2, 6));
            result = session.runValues(List.of(sequence(matrix), extra, index(0), floats(Shape.of(2, 1), 29, 31)));
            gradients(result.get(0));
            verify(result.get(1), floats(Shape.of(2, 1), 29, 31));
        });
    }

    @Test void selectsAcrossDerivedSegmentsWithoutDifferentiatingAnUnselectedSingularity() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(VARIABLE);
        var graph = GraphProto.newBuilder().setName("derived_segment_selection")
                .addInput(valueInfo("source", type)).addInput(valueInfo("extra", type))
                .addInput(valueInfo("parts", OnnxTensor.INT64.descriptor(VARIABLE)))
                .addInput(valueInfo("insert", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(valueInfo("select", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("SplitToSequence", "chunks", "source", "parts"))
                .addNode(node("Sqrt", "singular", "extra"))
                .addNode(node("SequenceInsert", "combined", "chunks", "singular", "insert"))
                .addNode(node("SequenceAt", "member", "combined", "select"));
        squaredLoss(graph, "member");
        graph.addNode(gradient(List.of("source", "extra"), List.of("parts", "insert", "select"),
                        List.of("d_source", "d_extra"), "source", "extra", "parts", "insert", "select"))
                .addOutput(valueInfo("d_source", type)).addOutput(valueInfo("d_extra", type));
        eachCpu(graph, session -> {
            var source = floats(Shape.of(2), 3, 5);
            var parts = HostValue.longs(Shape.of(2), 1, 1);
            var unselected = session.runValues(List.of(source, floats(Shape.of(1), -4), parts, index(1), index(-1)));
            verify(unselected.getFirst(), floats(Shape.of(2), 0, 10));
            verify(unselected.getLast(), floats(Shape.of(1), 0));
            var selected = session.runValues(List.of(source, floats(Shape.of(1), 4), parts, index(1), index(1)));
            verify(selected.getFirst(), floats(Shape.of(2), 0, 0));
            verify(selected.getLast(), floats(Shape.of(1), 1));
        });
    }

    @Test void selectsKnownMembersAtTheReplacementPointWithoutEnteringOtherBranches() throws Exception {
        var shape = Shape.of(2);
        var type = OnnxTensor.FLOAT32.descriptor(shape);
        var position = OnnxTensor.INT64.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("known_members_at_point")
                .addInput(valueInfo("source", type)).addInput(valueInfo("extra", type))
                .addInput(valueInfo("position", position)).addInput(valueInfo("point", position))
                .addNode(node("Sqrt", "singular", "extra"))
                .addNode(node("SequenceConstruct", "members", "source", "singular"))
                .addNode(node("SequenceAt", "member", "members", "position"));
        squaredLoss(graph, "member");
        graph.addNode(gradient(List.of("source", "extra"), List.of("position"), List.of("d_source", "d_extra"),
                        "source", "extra", "point"))
                .addOutput(valueInfo("d_source", type)).addOutput(valueInfo("d_extra", type));
        eachCpu(graph, session -> {
            var source = floats(shape, 2, 3);
            var first = session.runValues(List.of(source, floats(shape, -4, -9), index(1), index(0)));
            verify(first.getFirst(), floats(shape, 4, 6));
            verify(first.getLast(), floats(shape, 0, 0));
            var last = session.runValues(List.of(source, floats(shape, 4, 9), index(0), index(-1)));
            verify(last.getFirst(), floats(shape, 0, 0));
            verify(last.getLast(), floats(shape, 1, 1));
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(source, floats(shape, 4, 9), index(0), index(2))));
        });
    }

    @Test void selectsOneOfSeveralPublicationsOfAPinnedTensorKernel() throws Exception {
        var sourceType = OnnxTensor.FLOAT32.descriptor(Shape.of(3));
        var axis = OnnxTensor.INT64.descriptor(Shape.of(1));
        var scalar = OnnxTensor.INT64.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("shared_pinned_members")
                .addInput(valueInfo("source", sourceType)).addInput(valueInfo("end", axis))
                .addInput(valueInfo("index", scalar)).addInput(valueInfo("point", scalar))
                .addInput(valueInfo("axis_at_point", axis))
                .addInitializer(OnnxQuantizedTest.tensor("start", OnnxTensor.INT64, Shape.of(1)).addInt64Data(0))
                .addInitializer(OnnxQuantizedTest.tensor("axes", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1))
                .addInitializer(OnnxQuantizedTest.tensor("two", OnnxTensor.FLOAT32, SCALAR).addFloatData(2))
                .addValueInfo(valueInfo("window", OnnxTensor.FLOAT32.descriptor(Shape.of(2))))
                .addNode(node("Slice", "window", "source", "start", "end"))
                .addNode(node("Mul", "scaled", "window", "two"))
                .addNode(node("Mul", "square", "window", "window"))
                .addNode(node("SequenceConstruct", "members", "scaled", "square"))
                .addNode(node("SequenceAt", "member", "members", "index"))
                .addNode(node("ReduceSum", "loss", "member", "axes").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source"), List.of("end", "index", "axes"), List.of("derivative"),
                        "source", "end", "point", "axis_at_point"))
                .addOutput(valueInfo("derivative", sourceType));
        var wire = directory.resolve("shared-pinned-members.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var file = directory.resolve("shared-pinned-members.synmodel");
        Artifacts.save(file, Onnx.read(wire));
        var model = Artifacts.load(file);
        var source = floats(Shape.of(3), 2, 3, 5);
        var end = HostValue.longs(Shape.of(1), 2);
        var reduction = HostValue.longs(Shape.of(1), 0);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            verify(session.runValues(List.of(source, end, index(0), index(0), reduction)).getFirst(), floats(Shape.of(3), 2, 2, 0));
            verify(session.runValues(List.of(source, end, index(0), index(1), reduction)).getFirst(), floats(Shape.of(3), 4, 6, 0));
        }
    }

    @Test void returnsPerMemberJacobianSlicesForRuntimeLengthsIncludingZeroAxes() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var vectors = new ValueType.Sequence(vector);
        var matrices = new ValueType.Sequence(new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(
                Shape.ofDimensions(OnnxValueTypes.unknown(), OnnxValueTypes.unknown()))));
        var graph = GraphProto.newBuilder().setName("runtime_sequence_jacobian")
                .addInput(OnnxValueTypes.port("source", vectors))
                .addNode(node("ConcatFromSequence", "loss", "source").addAttribute(integer("axis", 0)))
                .addNode(gradient(List.of("source"), List.of(), List.of("derivative"), "source"))
                .addOutput(OnnxValueTypes.port("derivative", matrices));
        eachCpu(graph, session -> {
            gradients(session.runValues(List.of(sequence(vector, floats(Shape.of(1), 3), floats(Shape.of(2), 5, 7)))).getFirst(),
                    floats(Shape.of(3, 1), 1, 0, 0), floats(Shape.of(3, 2), 0, 0, 1, 0, 0, 1));
            gradients(session.runValues(List.of(sequence(vector, floats(Shape.of(0)), floats(Shape.of(0))))).getFirst(),
                    floats(Shape.of(0, 0)), floats(Shape.of(0, 0)));
        });
    }

    private static void squaredLoss(GraphProto.Builder graph, String value) {
        graph.addNode(node("Mul", "square", value, value))
                .addNode(node("ReduceSum", "loss", "square").addAttribute(integer("keepdims", 0)));
    }

    private static NodeProto.Builder gradient(List<String> xs, List<String> zs, List<String> outputs, String... arguments) {
        return gradientOf("loss", xs, zs, outputs, arguments);
    }

    private static NodeProto.Builder gradientOf(String objective, List<String> xs, List<String> zs, List<String> outputs,
                                                String... arguments) {
        return NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient").addAllInput(List.of(arguments)).addAllOutput(outputs)
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(objective)))
                .addAttribute(names("xs", xs)).addAttribute(names("zs", zs));
    }

    @Test void differentiatesTheSelectedRowOfARuntimeSequenceMap() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var vectors = new ValueType.Sequence(vector);
        var body = GraphProto.newBuilder().setName("weighted_row")
                .addInput(OnnxValueTypes.port("x", vector))
                .addInput(valueInfo("gain", OnnxTensor.FLOAT32.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("weight", vector))
                .addNode(node("Mul", "weighted", "x", "weight"))
                .addNode(node("Mul", "scaled", "weighted", "gain"))
                .addNode(node("Mul", "result", "scaled", "scale"))
                .addOutput(OnnxValueTypes.port("result", vector));
        var graph = GraphProto.newBuilder().setName("runtime_sequence_map_gradient")
                .addInput(OnnxValueTypes.port("source", vectors)).addInput(OnnxValueTypes.port("weights", vectors))
                .addInput(valueInfo("scale", OnnxTensor.FLOAT32.descriptor(SCALAR)))
                .addInput(valueInfo("row", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("SequenceMap", "mapped", "source", "scale", "weights")
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(node("SequenceAt", "selected", "mapped", "row"))
                .addNode(node("ReduceSum", "loss", "selected").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source", "scale"), List.of("weights", "row"), List.of("d_source", "d_scale"),
                        "source", "scale", "weights", "row"))
                .addOutput(OnnxValueTypes.port("d_source", vectors)).addOutput(valueInfo("d_scale", OnnxTensor.FLOAT32.descriptor(SCALAR)));
        eachCpu(graph, session -> {
            var xs = sequence(vector, floats(Shape.of(2), 2, 3), floats(Shape.of(1), 5));
            var ws = sequence(vector, floats(Shape.of(2), 7, 11), floats(Shape.of(1), 13));
            var result = session.runValues(List.of(xs, ws, floats(SCALAR, 17), index(-1)));
            gradients(result.get(0), floats(Shape.of(2), 0, 0), floats(Shape.of(1), 3757));
            verify(result.get(1), floats(SCALAR, 2210));
            result = session.runValues(List.of(xs, ws, floats(SCALAR, 17), index(0)));
            gradients(result.get(0), floats(Shape.of(2), 2023, 3179), floats(Shape.of(1), 0));
            verify(result.get(1), floats(SCALAR, 1598));
            result = session.runValues(List.of(sequence(vector, floats(Shape.of(3), 2, 3, 5)),
                    sequence(vector, floats(Shape.of(3), 7, 11, 13)), floats(SCALAR, 2), index(-1)));
            gradients(result.get(0), floats(Shape.of(3), 28, 44, 52));
            verify(result.get(1), floats(SCALAR, 448));
        });
    }

    @Test void typedMapJacobianKeepsAliasedReplacementCoordinatesIndependent() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var member = new ValueType.Tensor(type);
        var rows = new ValueType.Sequence(member);
        var body = GraphProto.newBuilder().setName("two_independent_scales")
                .addInput(valueInfo("x", type))
                .addNode(node("Mul", "linear", "x", "a"))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "quadratic", "square", "b"))
                .addNode(node("Add", "value", "linear", "quadratic"))
                .addOutput(valueInfo("value", type));
        var graph = GraphProto.newBuilder().setName("aliased_typed_map_jacobian")
                .addInput(valueInfo("a", type)).addInput(OnnxValueTypes.port("source", rows))
                .addInput(valueInfo("b", type)).addInput(valueInfo("point", type))
                .addInput(valueInfo("row", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("SequenceMap", "mapped", "source").addAttribute(graph("body", body)))
                .addNode(node("SequenceAt", "loss", "mapped", "row"))
                .addNode(gradient(List.of("a", "source", "b"), List.of("row"), List.of("da", "dx", "db"),
                        "point", "source", "point", "row"))
                .addOutput(valueInfo("da", type)).addOutput(OnnxValueTypes.port("dx", rows)).addOutput(valueInfo("db", type));
        eachCpu(graph, session -> {
            var source = sequence(member, floats(SCALAR, 2), floats(SCALAR, -1));
            var values = session.runValues(List.of(floats(SCALAR, 7), source, floats(SCALAR, 11), floats(SCALAR, 3), index(0)));
            verify(values.getFirst(), floats(SCALAR, 2));
            gradients(values.get(1), floats(SCALAR, 15), floats(SCALAR, 0));
            verify(values.getLast(), floats(SCALAR, 4));
        });
    }

    @Test void gradientInALexicalBranchUsesTheEnclosingTypedObjectiveAtItsPoint() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var member = new ValueType.Tensor(type);
        var rows = new ValueType.Sequence(member);
        var row = GraphProto.newBuilder().setName("square_row").addInput(valueInfo("item", type))
                .addNode(node("Mul", "square", "item", "item")).addOutput(valueInfo("square", type));
        var yes = GraphProto.newBuilder().setName("differentiate")
                .addNode(gradient(List.of("source"), List.of("index"), List.of("gradient"), "point", "index"))
                .addOutput(OnnxValueTypes.port("gradient", rows));
        var no = GraphProto.newBuilder().setName("skip")
                .addNode(node("Identity", "original", "point")).addOutput(OnnxValueTypes.port("original", rows));
        var graph = GraphProto.newBuilder().setName("enclosing_typed_objective")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(OnnxValueTypes.port("point", rows))
                .addInput(valueInfo("index", OnnxTensor.INT64.descriptor(SCALAR)));
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        graph.addInput(valueInfo("enabled", flag))
                .addNode(node("SequenceMap", "mapped", "source").addAttribute(graph("body", row)))
                .addNode(node("SequenceAt", "loss", "mapped", "index"))
                .addNode(node("If", "result", "enabled").addAttribute(graph("then_branch", yes)).addAttribute(graph("else_branch", no)))
                .addOutput(OnnxValueTypes.port("result", rows));
        eachCpu(graph, session -> {
            var source = sequence(member, floats(SCALAR, 2), floats(SCALAR, 3));
            var point = sequence(member, floats(SCALAR, -4), floats(SCALAR, 5));
            gradients(session.runValues(List.of(source, point, index(1), HostValue.copyOf(flag, new byte[]{1}))).getFirst(),
                    floats(SCALAR, 0), floats(SCALAR, 10));
            gradients(session.runValues(List.of(source, point, index(1), HostValue.copyOf(flag, new byte[]{0}))).getFirst(),
                    floats(SCALAR, -4), floats(SCALAR, 5));
        });
    }

    @Test void gradientInALoopKeepsItsShadowedFormalSeparateFromAnOuterCapture() throws Exception {
        var f32 = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var i64 = OnnxTensor.INT64.descriptor(SCALAR);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var member = new ValueType.Tensor(f32);
        var rows = new ValueType.Sequence(member);
        var body = GraphProto.newBuilder().setName("shadowed_coordinate")
                .addInput(valueInfo("step", i64)).addInput(valueInfo("active", bool)).addInput(valueInfo("x", f32))
                .addNode(node("SequenceAt", "factor", "source", "index"))
                .addNode(node("Mul", "square", "x", "x"))
                .addNode(node("Mul", "scaled", "square", "outer"))
                .addNode(node("Mul", "loss", "scaled", "factor"))
                .addNode(gradient(List.of("x"), List.of("outer", "factor"), List.of("gradient"), "x", "outer", "factor"))
                .addOutput(valueInfo("active", bool)).addOutput(valueInfo("gradient", f32));
        var graph = GraphProto.newBuilder().setName("outer_and_carried_x")
                .addInput(valueInfo("x", f32)).addInput(valueInfo("initial", f32)).addInput(valueInfo("limit", i64))
                .addInput(OnnxValueTypes.port("source", rows)).addInput(valueInfo("index", i64))
                .addNode(node("Mul", "outer", "x", "x"))
                .addNode(node("Loop", "result", "limit", "", "initial").addAttribute(graph("body", body)))
                .addOutput(valueInfo("result", f32));
        eachCpu(graph, session -> {
            var source = sequence(member, floats(SCALAR, 5));
            verify(session.runValues(List.of(floats(SCALAR, 2), floats(SCALAR, 3), index(0), source, index(0))).getFirst(),
                    floats(SCALAR, 3));
            verify(session.runValues(List.of(floats(SCALAR, 2), floats(SCALAR, 3), index(1), source, index(0))).getFirst(),
                    floats(SCALAR, 120));
        });
    }

    @Test void gradientTreatsANamedInitializerAsAnIndependentCoordinate() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var member = new ValueType.Tensor(type);
        var rows = new ValueType.Sequence(member);
        var graph = GraphProto.newBuilder().setName("initializer_gradient_coordinate")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(valueInfo("point", type))
                .addInput(valueInfo("index", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInitializer(OnnxQuantizedTest.tensor("initial", OnnxTensor.FLOAT32, SCALAR).addFloatData(2))
                .addInitializer(OnnxQuantizedTest.tensor("gain", OnnxTensor.FLOAT32, SCALAR).addFloatData(3))
                .addNode(node("SequenceAt", "coefficient", "source", "index"))
                .addNode(node("Mul", "square", "initial", "initial"))
                .addNode(node("Mul", "weighted", "square", "coefficient"))
                .addNode(node("Mul", "loss", "weighted", "gain"))
                .addNode(gradient(List.of("initial"), List.of("source", "index", "gain"), List.of("gradient"),
                        "point", "source", "index", "point"))
                .addNode(gradient(List.of("initial"), List.of("source", "index", "gain"), List.of("same"),
                        "initial", "source", "index", "gain"))
                .addOutput(valueInfo("gradient", type)).addOutput(valueInfo("same", type));
        eachCpu(graph, session -> {
            var source = sequence(member, floats(SCALAR, 3), floats(SCALAR, 5));
            var result = session.runValues(List.of(source, floats(SCALAR, 7), index(-1)));
            verify(result.getFirst(), floats(SCALAR, 490));
            verify(result.getLast(), floats(SCALAR, 60));
        });
    }

    @Test void gradientTreatsAComputedIntermediateAsAnIndependentCoordinate() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var member = new ValueType.Tensor(type);
        var rows = new ValueType.Sequence(member);
        var graph = GraphProto.newBuilder().setName("computed_gradient_coordinate")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(valueInfo("x", type)).addInput(valueInfo("point", type))
                .addInput(valueInfo("index", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("SequenceAt", "coefficient", "source", "index"))
                .addNode(node("Mul", "coordinate", "x", "x"))
                .addNode(node("Mul", "square", "coordinate", "coordinate"))
                .addNode(node("Mul", "loss", "square", "coefficient"))
                .addNode(gradient(List.of("coordinate"), List.of("coefficient"), List.of("gradient"),
                        "point", "coefficient"))
                .addOutput(valueInfo("gradient", type));
        eachCpu(graph, session -> {
            var source = sequence(member, floats(SCALAR, 3), floats(SCALAR, 5));
            var result = session.runValues(List.of(source, floats(SCALAR, 3), floats(SCALAR, -2), index(-1)));
            verify(result.getFirst(), floats(SCALAR, -20));
        });
    }

    @Test void gradientRebindsFoldedShapeAndSizeAtTheReplacementRank() throws Exception {
        var ranked = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var unranked = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.unranked()));
        var graph = GraphProto.newBuilder().setName("geometry_at_replacement")
                .addInput(valueInfo("x", ranked)).addInput(OnnxValueTypes.port("replacement", unranked))
                .addNode(node("Shape", "selected_extent", "x").addAttribute(integer("start", -2)).addAttribute(integer("end", -1)))
                .addNode(node("Size", "lanes", "x"))
                .addNode(node("ReduceProd", "selected", "selected_extent").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "integer_factor", "lanes", "selected"))
                .addNode(node("Cast", "factor", "integer_factor").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("ReduceSum", "sum", "x").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "sum", "factor"))
                .addNode(gradient(List.of("x"), List.of(), List.of("dx"), "replacement"))
                .addOutput(OnnxValueTypes.port("dx", unranked));
        var model = loadNative(graph);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var x = floats(Shape.of(2), 3, 5);
            var point = floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
            verify(session.runValues(List.of(x, point)).getFirst(), floats(Shape.of(2, 3), 8, 8, 8, 8, 8, 8));
            verify(session.runValues(List.of(x, x)).getFirst(), floats(Shape.of(2), 3, 3));
        }
        // A direct ONNX tensor port must declare its rank. The native model can
        // preserve both replacement ranks; narrowing the port would change its contract.
        var destination = directory.resolve("exported.onnx");
        var refusal = assertThrows(IOException.class, () -> Onnx.write(destination, model, Onnx.WeightStorage.AUTO));
        assertTrue(refusal.getMessage().contains("input 'replacement' (FLOAT) requires a declared rank"), refusal::getMessage);
        assertFalse(Files.exists(destination));
    }

    @Test void gradientRebindsFoldedSizeAtTheSameRank() throws Exception {
        var scalar = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var original = OnnxTensor.INT64.descriptor(Shape.of(2));
        var replacement = OnnxTensor.INT64.descriptor(VARIABLE);
        var graph = GraphProto.newBuilder().setName("folded_size_at_replacement")
                .addInput(valueInfo("x", scalar)).addInput(valueInfo("z", original)).addInput(valueInfo("point", replacement))
                .addInput(OnnxValueTypes.port("tag", new ValueType.Text(SCALAR)))
                .addNode(node("Size", "lanes", "z"))
                .addNode(node("Cast", "factor", "lanes").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("Mul", "loss", "x", "factor"))
                .addNode(gradient(List.of("x"), List.of("z"), List.of("dx"), "x", "point"))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("dx", scalar));
        eachCpu(graph, session -> {
            var results = session.runValues(List.of(floats(SCALAR, 5), HostValue.longs(Shape.of(2), 0, 0),
                    HostValue.longs(Shape.of(3), 0, 0, 0), StringTensorValue.of(SCALAR, List.of("folded size"))));
            verify(results.getFirst(), floats(SCALAR, 10));
            verify(results.getLast(), floats(SCALAR, 3));
        });
    }

    @Test void gradientRebindsOriginalReshapeAndGatherOperandsWithoutChangingForward() throws Exception {
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(6));
        var sizes = OnnxTensor.INT64.descriptor(Shape.of(2));
        var axis = OnnxTensor.INT64.descriptor(SCALAR);
        var graph = GraphProto.newBuilder().setName("reshape_at_replacement")
                .addInput(valueInfo("x", data)).addInput(valueInfo("request", sizes)).addInput(valueInfo("position", axis))
                .addInitializer(OnnxQuantizedTest.tensor("shape", OnnxTensor.INT64, sizes.shape()).addInt64Data(3).addInt64Data(2))
                .addNode(node("Constant", "row").addAttribute(AttributeProto.newBuilder().setName("value")
                        .setType(AttributeType.TENSOR).setT(OnnxQuantizedTest.tensor("row_literal", OnnxTensor.INT64, SCALAR)
                                .addInt64Data(-1))))
                .addNode(node("Reshape", "matrix", "x", "shape"))
                .addNode(node("Gather", "selection", "matrix", "row").addAttribute(integer("axis", -2)))
                .addNode(node("ReduceSum", "loss", "selection").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("x"), List.of("shape", "row"), List.of("dx"), "x", "request", "position"))
                .addOutput(valueInfo("dx", data)).addOutput(valueInfo("selection", OnnxTensor.FLOAT32.descriptor(VARIABLE)));
        eachCpu(graph, session -> {
            var x = floats(Shape.of(6), 1, 2, 3, 4, 5, 6);
            var wide = session.runValues(List.of(x, HostValue.longs(sizes.shape(), 2, 3), index(1)));
            verify(wide.getFirst(), floats(Shape.of(6), 0, 0, 0, 1, 1, 1));
            verify(wide.getLast(), floats(Shape.of(2), 5, 6));
            verify(session.runValues(List.of(x, HostValue.longs(sizes.shape(), 3, 2), index(1))).getFirst(),
                    floats(Shape.of(6), 0, 0, 1, 1, 0, 0));
            verify(session.runValues(List.of(x, HostValue.longs(sizes.shape(), 3, 2), index(-1))).getFirst(),
                    floats(Shape.of(6), 0, 0, 0, 0, 1, 1));
        });
    }

    @Test void gradientCutsOneSplitPublicationWithoutDroppingTheOther() throws Exception {
        var pair = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var part = OnnxTensor.FLOAT32.descriptor(Shape.of(1));
        var graph = GraphProto.newBuilder().setName("split_coordinate")
                .addInput(valueInfo("x", pair)).addInput(valueInfo("replacement", part))
                .addNode(node("Split", "left", "x").addOutput("right").addAttribute(integer("num_outputs", 2)))
                .addNode(node("Mul", "product", "left", "right"))
                .addNode(node("ReduceSum", "loss", "product").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("left", "x"), List.of(), List.of("d_left", "d_x"), "replacement", "x"))
                .addOutput(valueInfo("d_left", part)).addOutput(valueInfo("d_x", pair));
        eachCpu(graph, session -> {
            var derivative = session.runValues(List.of(floats(Shape.of(2), 3, 5), floats(Shape.of(1), 7)));
            verify(derivative.getFirst(), floats(Shape.of(1), 5));
            verify(derivative.getLast(), floats(Shape.of(2), 0, 7));
        });
    }

    @Test void gradientCutsOneSplitPublicationAndUsesReplacementLengthsForItsSibling() throws Exception {
        var inputShape = Shape.of(4);
        var partShape = Shape.of(1);
        var lengthShape = Shape.of(2);
        var data = OnnxTensor.FLOAT32.descriptor(inputShape);
        var part = OnnxTensor.FLOAT32.descriptor(partShape);
        var lengths = OnnxTensor.INT64.descriptor(lengthShape);
        var graph = GraphProto.newBuilder().setName("split_coordinate_replacement_lengths")
                .addInput(valueInfo("x", data)).addInput(valueInfo("replacement", part))
                .addInput(valueInfo("lengths_at", lengths))
                .addInitializer(OnnxQuantizedTest.tensor("lengths", OnnxTensor.INT64, lengthShape).addInt64Data(1).addInt64Data(3))
                .addNode(node("Split", "left", "x", "lengths").addOutput("right"))
                .addNode(node("Mul", "product", "left", "right"))
                .addNode(node("ReduceSum", "loss", "product").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("left", "x"), List.of("lengths"), List.of("d_left", "d_x"),
                        "replacement", "x", "lengths_at"))
                .addOutput(valueInfo("d_left", part)).addOutput(valueInfo("d_x", data));
        eachCpu(graph, session -> {
            var derivative = session.runValues(List.of(floats(inputShape, 2, 3, 5, 11),
                    floats(partShape, 7), HostValue.longs(lengthShape, 2, 2)));
            verify(derivative.getFirst(), floats(partShape, 16));
            verify(derivative.getLast(), floats(inputShape, 0, 0, 7, 7));
        });
    }

    @Test void gradientCutsAnEnclosingCoordinateWithoutLosingItsIndependentSibling() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var rows = new ValueType.Sequence(new ValueType.Tensor(type));
        var yes = GraphProto.newBuilder().setName("differentiate")
                .addNode(gradient(List.of("coordinate", "x"), List.of("coefficient"), List.of("dc", "dx"),
                        "point", "x", "coefficient"))
                .addOutput(valueInfo("dc", type)).addOutput(valueInfo("dx", type));
        var no = GraphProto.newBuilder().setName("original")
                .addOutput(valueInfo("coordinate", type)).addOutput(valueInfo("sibling", type));
        var model = GraphProto.newBuilder().setName("lexical_cut_with_independent_sibling")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(valueInfo("x", type)).addInput(valueInfo("point", type))
                .addInput(valueInfo("index", OnnxTensor.INT64.descriptor(SCALAR))).addInput(valueInfo("enabled", flag))
                .addNode(node("SequenceAt", "coefficient", "source", "index"))
                .addNode(node("Add", "sibling", "x", "x"))
                .addNode(node("Mul", "coordinate", "x", "x"))
                .addNode(node("Mul", "product", "coordinate", "sibling"))
                .addNode(node("Mul", "loss", "product", "coefficient"))
                .addNode(node("If", "dc", "enabled").addOutput("dx")
                        .addAttribute(graph("then_branch", yes)).addAttribute(graph("else_branch", no)))
                .addOutput(valueInfo("dc", type)).addOutput(valueInfo("dx", type));
        eachCpu(model, session -> {
            var source = sequence(new ValueType.Tensor(type), floats(SCALAR, 5));
            var x = floats(SCALAR, 3);
            var point = floats(SCALAR, -2);
            var at = index(0);
            var gradients = session.runValues(List.of(source, x, point, at, HostValue.copyOf(flag, new byte[]{1})));
            verify(gradients.getFirst(), floats(SCALAR, 30));
            verify(gradients.getLast(), floats(SCALAR, -20));
            var primal = session.runValues(List.of(source, x, point, at, HostValue.copyOf(flag, new byte[]{0})));
            verify(primal.getFirst(), floats(SCALAR, 9));
            verify(primal.getLast(), floats(SCALAR, 6));
        });
    }

    @Test void mappedGradientExecutesOnlyTheChosenNativeRowBranch() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var scalar = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var bool = new ValueType.Tensor(OnnxTensor.BOOL.descriptor(SCALAR));
        var vectors = new ValueType.Sequence(vector);
        var flags = new ValueType.Sequence(bool);
        var selected = GraphProto.newBuilder().setName("first_lane")
                .addNode(node("Gather", "chosen", "member", "lane"))
                .addOutput(valueInfo("chosen", scalar));
        var all = GraphProto.newBuilder().setName("all_lanes")
                .addNode(node("ReduceSum", "total", "member").addAttribute(integer("keepdims", 0)))
                .addOutput(valueInfo("total", scalar));
        var body = GraphProto.newBuilder().setName("conditional_row")
                .addInput(OnnxValueTypes.port("member", vector)).addInput(OnnxValueTypes.port("first", bool))
                .addNode(node("If", "weight", "first").addAttribute(graph("then_branch", selected))
                        .addAttribute(graph("else_branch", all)))
                .addNode(node("Mul", "row_loss", "weight", "gain"))
                .addOutput(valueInfo("row_loss", scalar));
        var model = GraphProto.newBuilder().setName("conditional_sequence_map")
                .addInput(OnnxValueTypes.port("x", vectors)).addInput(OnnxValueTypes.port("flags", flags))
                .addInput(valueInfo("gain", scalar)).addInput(valueInfo("lane", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("SequenceMap", "rows", "x", "flags").addAttribute(graph("body", body)))
                .addNode(node("ConcatFromSequence", "flat", "rows").addAttribute(integer("axis", 0))
                        .addAttribute(integer("new_axis", 1)))
                .addNode(node("ReduceSum", "loss", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("x", "gain"), List.of("flags", "lane"), List.of("dx", "dg"),
                        "x", "gain", "flags", "lane"))
                .addOutput(OnnxValueTypes.port("dx", vectors)).addOutput(valueInfo("dg", scalar));
        var off = HostValue.copyOf(bool.descriptor(), new byte[]{0});
        var on = HostValue.copyOf(bool.descriptor(), new byte[]{1});
        var x = sequence(vector, floats(Shape.of(0)), floats(Shape.of(2), 2, 9), floats(Shape.of(3), -3, 5, 1));
        eachCpu(model, session -> {
            var actual = session.runValues(List.of(x, sequence(bool, off, on, off), floats(SCALAR, 4), index(0)));
            gradients(actual.getFirst(), floats(Shape.of(0)), floats(Shape.of(2), 4, 0), floats(Shape.of(3), 4, 4, 4));
            verify(actual.getLast(), floats(SCALAR, 5));
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(x, sequence(bool, on, off, off), floats(SCALAR, 4), index(0))));
        });
    }

    @Test void differentiatesMappedRowLoopsByTheirActualIterationCounts() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var scalar = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var integer = new ValueType.Tensor(OnnxTensor.INT64.descriptor(SCALAR));
        var vectors = new ValueType.Sequence(vector);
        var stops = new ValueType.Sequence(integer);
        var step = GraphProto.newBuilder().setName("scale_once")
                .addInput(OnnxValueTypes.port("iteration", integer)).addInput(valueInfo("previous", bool))
                .addInput(OnnxValueTypes.port("carry", vector))
                .addNode(node("Less", "more", "iteration", "stop"))
                .addNode(node("Mul", "next", "carry", "gain"))
                .addOutput(valueInfo("more", bool)).addOutput(OnnxValueTypes.port("next", vector));
        var body = GraphProto.newBuilder().setName("iterated_row")
                .addInput(OnnxValueTypes.port("member", vector)).addInput(OnnxValueTypes.port("stop", integer))
                .addNode(node("Loop", "result", "limit", "go", "member").addAttribute(graph("body", step)))
                .addOutput(OnnxValueTypes.port("result", vector));
        var model = GraphProto.newBuilder().setName("loop_sequence_map")
                .addInput(OnnxValueTypes.port("x", vectors)).addInput(OnnxValueTypes.port("stops", stops))
                .addInput(valueInfo("gain", scalar)).addInput(valueInfo("limit", integer.descriptor())).addInput(valueInfo("go", bool))
                .addNode(node("SequenceMap", "rows", "x", "stops").addAttribute(graph("body", body)))
                .addNode(node("ConcatFromSequence", "flat", "rows").addAttribute(integer("axis", 0)))
                .addNode(node("ReduceSum", "loss", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("x", "gain"), List.of("stops", "limit", "go"), List.of("dx", "dg"),
                        "x", "gain", "stops", "limit", "go"))
                .addOutput(OnnxValueTypes.port("dx", vectors)).addOutput(valueInfo("dg", scalar));
        var source = sequence(vector, floats(Shape.of(2), 2, -1), floats(Shape.of(1), 5));
        var counts = sequence(integer, index(0), index(1));
        var on = HostValue.copyOf(bool, new byte[]{1});
        var off = HostValue.copyOf(bool, new byte[]{0});
        eachCpu(model, session -> {
            var values = session.runValues(List.of(source, counts, floats(SCALAR, 3), index(5), on));
            gradients(values.getFirst(), floats(Shape.of(2), 3, 3), floats(Shape.of(1), 9));
            verify(values.getLast(), floats(SCALAR, 31));
            values = session.runValues(List.of(source, counts, floats(SCALAR, 3), index(1), on));
            gradients(values.getFirst(), floats(Shape.of(2), 3, 3), floats(Shape.of(1), 3));
            verify(values.getLast(), floats(SCALAR, 6));
            values = session.runValues(List.of(source, counts, floats(SCALAR, 3), index(5), off));
            gradients(values.getFirst(), floats(Shape.of(2), 1, 1), floats(Shape.of(1), 1));
            verify(values.getLast(), floats(SCALAR, 0));
        });
    }

    @Test void mappedModernScansUseEachRowsTimeExtentAndSignedAxis() throws Exception {
        var matrix = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(
                new StaticDimension(2), VARIABLE.dimension(0))));
        var column = OnnxTensor.FLOAT32.descriptor(Shape.of(2));
        var scalar = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var matrices = new ValueType.Sequence(matrix);
        var step = GraphProto.newBuilder().setName("scale_column")
                .addInput(valueInfo("column", column))
                .addNode(node("Mul", "scaled", "column", "gain"))
                .addOutput(valueInfo("scaled", column));
        var row = GraphProto.newBuilder().setName("reverse_row")
                .addInput(OnnxValueTypes.port("matrix", matrix))
                .addNode(node("Scan", "history", "matrix").addAttribute(graph("body", step))
                        .addAttribute(integer("num_scan_inputs", 1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_input_axes").setType(AttributeType.INTS).addInts(-1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_input_directions").setType(AttributeType.INTS).addInts(1))
                        .addAttribute(AttributeProto.newBuilder().setName("scan_output_axes").setType(AttributeType.INTS).addInts(1)))
                .addOutput(OnnxValueTypes.port("history", matrix));
        var model = GraphProto.newBuilder().setName("modern_scan_in_map")
                .addInput(OnnxValueTypes.port("x", matrices)).addInput(valueInfo("gain", scalar))
                .addNode(node("SequenceMap", "rows", "x").addAttribute(graph("body", row)))
                .addNode(node("ConcatFromSequence", "flat", "rows").addAttribute(integer("axis", 1)))
                .addNode(node("ReduceSum", "loss", "flat").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("x", "gain"), List.of(), List.of("dx", "dg"), "x", "gain"))
                .addOutput(OnnxValueTypes.port("rows", matrices))
                .addOutput(OnnxValueTypes.port("dx", matrices)).addOutput(valueInfo("dg", scalar));
        var point = sequence(matrix, floats(Shape.of(2, 2), 1, 2, 3, 4),
                floats(Shape.of(2, 0)), floats(Shape.of(2, 1), 5, 6));
        eachCpu(model, session -> {
            var actual = session.runValues(List.of(point, floats(SCALAR, 3)));
            gradients(actual.getFirst(), floats(Shape.of(2, 2), 6, 3, 12, 9),
                    floats(Shape.of(2, 0)), floats(Shape.of(2, 1), 15, 18));
            gradients(actual.get(1), floats(Shape.of(2, 2), 3, 3, 3, 3),
                    floats(Shape.of(2, 0)), floats(Shape.of(2, 1), 3, 3));
            verify(actual.getLast(), floats(SCALAR, 21));
        });
    }

    @Test void stochasticMapUsesItsPrimalEntryCursorWithoutCommittingDerivativeDraws() throws Exception {
        var data = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var rows = new ValueType.Sequence(data);
        var mask = new ValueType.Tensor(OnnxTensor.BOOL.descriptor(VARIABLE));
        var gain = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var mode = OnnxTensor.BOOL.descriptor(SCALAR);
        var enabled = GraphProto.newBuilder().setName("sampled_row")
                .addInitializer(TensorProto.newBuilder().setName("row_scale_bits").setDataType(OnnxTensor.UINT8.number).addInt32Data(2))
                .addNode(node("Cast", "row_scale", "row_scale_bits").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("RandomUniformLike", "unused_draw", "row_input"))
                .addNode(node("Identity", "drop_input", "row_input"))
                .addNode(node("Dropout", "dropped", "drop_input", "", "active").addOutput("kept")
                        .addAttribute(integer("seed", 91)))
                .addNode(node("Mul", "scaled", "dropped", "row_scale"))
                .addNode(node("Mul", "weighted", "scaled", "row_gain"))
                .addNode(node("Mul", "squared", "weighted", "weighted"))
                .addOutput(OnnxValueTypes.port("squared", data)).addOutput(OnnxValueTypes.port("kept", mask));
        var disabled = GraphProto.newBuilder().setName("ordinary_row")
                .addNode(node("Dropout", "unchanged", "row_input").addOutput("kept"))
                .addNode(node("Mul", "squared", "unchanged", "unchanged"))
                .addOutput(OnnxValueTypes.port("squared", data)).addOutput(OnnxValueTypes.port("kept", mask));
        var body = GraphProto.newBuilder().setName("stochastic_row")
                .addInput(OnnxValueTypes.port("member", data))
                .addInput(valueInfo("row_gain", gain))
                .addNode(node("Identity", "row_input", "member"))
                .addNode(node("If", "result", "active").addOutput("mask")
                        .addAttribute(graph("then_branch", enabled)).addAttribute(graph("else_branch", disabled)))
                .addOutput(OnnxValueTypes.port("result", data)).addOutput(OnnxValueTypes.port("mask", mask));
        var graph = GraphProto.newBuilder().setName("stochastic_map_gradient")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(OnnxValueTypes.port("point", rows))
                .addInput(valueInfo("active", mode)).addInput(valueInfo("row", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(valueInfo("gain", gain)).addInput(valueInfo("new_gain", gain))
                .addInput(valueInfo("draw_template", OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))))
                .addInput(valueInfo("new_template", OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))))
                .addNode(node("RandomUniform", "before").addAttribute(AttributeProto.newBuilder().setName("shape")
                        .setType(AttributeType.INTS).addInts(11)))
                .addNode(node("RandomUniformLike", "unpublished_prefix", "draw_template"))
                .addNode(node("SequenceMap", "mapped", "source", "gain").addOutput("masks").addAttribute(graph("body", body)))
                .addNode(node("SequenceAt", "selected", "mapped", "row"))
                .addNode(node("ReduceSum", "loss", "selected").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source"), List.of("row", "active", "gain"), List.of("at_source"),
                        "source", "row", "active", "gain"))
                .addNode(gradient(List.of("source"), List.of("row", "active", "gain", "draw_template"), List.of("at_point"),
                        "point", "row", "active", "new_gain", "new_template"))
                .addOutput(valueInfo("before", OnnxTensor.FLOAT32.descriptor(Shape.of(11))))
                .addOutput(OnnxValueTypes.port("masks", new ValueType.Sequence(mask)))
                .addOutput(OnnxValueTypes.port("at_source", rows)).addOutput(OnnxValueTypes.port("at_point", rows));
        var onnx = directory.resolve("stochastic-map.onnx");
        Files.write(onnx, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var saved = directory.resolve("stochastic-map.synmodel");
        Artifacts.save(saved, Onnx.read(onnx));
        var model = Artifacts.load(saved);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertFalse(containsRandomDraw(gradientKernel(steps, "at_source")));
        assertTrue(containsRandomDraw(gradientKernel(steps, "at_point")));
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        var forbidden = directory.resolve("nonportable.onnx");
        assertTrue(assertThrows(IOException.class, () -> Onnx.write(forbidden, model)).getMessage().contains("RNG"));
        assertTrue(Files.notExists(forbidden));
        var original = new float[]{1, 2, 3, 4, 5};
        var replacement = new float[]{7, -11, 13, -17, 19};
        var source = sequence(data, floats(Shape.of(5), original), floats(Shape.of(3), 1, 1, 1));
        var point = sequence(data, floats(Shape.of(5), replacement), floats(Shape.of(3), 2, 3, 5));
        var active = HostValue.copyOf(mode, new byte[]{1});
        var forwardGain = floats(SCALAR, 2);
        var replacementGain = floats(SCALAR, 3);
        var prefix = floats(Shape.of(2), 7, 11);
        var newPrefix = floats(Shape.of(0));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var initial = session.snapshot();
            var entry = initial.data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            for (int call = 1; call <= 2; call++) {
                var output = session.runValues(List.of(source, point, active, index(0), forwardGain, replacementGain, prefix, newPrefix));
                var kept = ((HostValue) ((SequenceValue) output.get(1)).elements().getFirst()).toByteArray();
                var atSource = new float[5];
                var atPoint = new float[5];
                long position = entry[1] + (call - 1) * (13 + 2 * (5 + 3)) + 11 + original.length;
                for (int i = 0; i < kept.length; i++) {
                    if (kept[i] != 0) atSource[i] = 128 * original[i];
                    if (splitmix(91, position + i) < 0) atPoint[i] = 288 * replacement[i];
                }
                gradients(output.get(2), floats(Shape.of(5), atSource), floats(Shape.of(3), 0, 0, 0));
                gradients(output.get(3), floats(Shape.of(5), atPoint), floats(Shape.of(3), 0, 0, 0));
                long[] cursor = {entry[0], entry[1] + call * (13 + 2 * (5 + 3))};
                assertArrayEquals(cursor, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(source, point, active, index(2), forwardGain, replacementGain, prefix, newPrefix)), backend);
                assertArrayEquals(cursor, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            }
            session.restore(initial);
            var inactive = session.runValues(List.of(source, point, HostValue.copyOf(mode, new byte[]{0}), index(0),
                    forwardGain, replacementGain, prefix, newPrefix));
            gradients(inactive.get(2), floats(Shape.of(5), 2, 4, 6, 8, 10), floats(Shape.of(3), 0, 0, 0));
            gradients(inactive.get(3), floats(Shape.of(5), 14, -22, 26, -34, 38), floats(Shape.of(3), 0, 0, 0));
            assertArrayEquals(new long[]{entry[0], entry[1] + 13},
                    session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    private enum RowSelection { STANDARD, CUSTOM, CONSTANT }

    @ParameterizedTest
    @CsvSource({"false,STANDARD", "true,STANDARD", "false,CUSTOM", "false,CONSTANT"})
    void threadsChangedMapSuccessorsThroughInterleavedRandomEffects(boolean replacementFirst, RowSelection selection) throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var rows = new ValueType.Sequence(vector);
        var bit = new ValueType.Tensor(OnnxTensor.BOOL.descriptor(VARIABLE));
        var active = OnnxTensor.BOOL.descriptor(SCALAR);
        var prefix = GraphProto.newBuilder().setName("unused_random_rows")
                .addInput(OnnxValueTypes.port("member", vector))
                .addNode(node("RandomUniformLike", "draw", "member"))
                .addOutput(OnnxValueTypes.port("draw", vector));
        var sampled = GraphProto.newBuilder().setName("sampled_rows")
                .addInput(OnnxValueTypes.port("member", vector))
                .addNode(node("Dropout", "sample", "member", "", "active").addOutput("keep")
                        .addAttribute(integer("seed", 97)))
                .addOutput(OnnxValueTypes.port("sample", vector)).addOutput(OnnxValueTypes.port("keep", bit));
        var graph = GraphProto.newBuilder().setName("map_successors")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(OnnxValueTypes.port("point", rows))
                .addInput(valueInfo("active", active));
        boolean constant = selection == RowSelection.CONSTANT;
        boolean customSelection = selection == RowSelection.CUSTOM;
        if (constant) graph.addNode(node("Constant", "row").addAttribute(integer("value_int", 0)));
        else graph.addInput(valueInfo("row", OnnxTensor.INT64.descriptor(SCALAR)));
        graph.addNode(node("SequenceMap", "off_target", "source").addAttribute(graph("body", prefix)))
                .addNode(node("RandomUniform", "between").addAttribute(AttributeProto.newBuilder().setName("shape")
                        .setType(AttributeType.INTS).addInts(3)))
                .addNode(node("SequenceMap", "mapped", "source").addOutput("row_masks").addAttribute(graph("body", sampled)))
                .addNode(node("SequenceAt", "picked", "mapped", "row").setDomain(customSelection ? OnnxMapAdjointOps.DOMAIN : ""))
                .addNode(node("Dropout", "dropped", "picked", "", "active").addOutput("suffix_mask")
                        .addAttribute(integer("seed", 19)))
                .addNode(node("Relu", "positive", "dropped"))
                .addNode(node("ReduceSum", "loss", "positive").addAttribute(integer("keepdims", 0)));
        var samePoint = constant ? gradient(List.of("source"), List.of("active"), List.of("at_source"), "source", "active")
                : gradient(List.of("source"), List.of("row", "active"), List.of("at_source"), "source", "row", "active");
        var replacement = constant ? gradient(List.of("source"), List.of("active"), List.of("at_point"), "point", "active")
                : gradient(List.of("source"), List.of("row", "active"), List.of("at_point"), "point", "row", "active");
        graph.addNode(replacementFirst ? replacement : samePoint).addNode(replacementFirst ? samePoint : replacement)
                .addOutput(OnnxValueTypes.port("row_masks", new ValueType.Sequence(bit)))
                .addOutput(OnnxValueTypes.port("suffix_mask", bit))
                .addOutput(OnnxValueTypes.port("at_source", rows)).addOutput(OnnxValueTypes.port("at_point", rows));
        var wire = directory.resolve("map-successors.onnx");
        var wireModel = ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1));
        if (customSelection) wireModel.addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(OnnxMapAdjointOps.DOMAIN).setVersion(1));
        Files.write(wire, wireModel.build().toByteArray());
        var saved = directory.resolve("map-successors.synmodel");
        Artifacts.save(saved, Onnx.read(wire));
        var model = Artifacts.load(saved);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        if (!customSelection)
            assertFalse(containsRandomDraw(gradientKernel(steps, "at_source")), "same-point Jacobian must not execute a draw");
        assertTrue(containsRandomDraw(gradientKernel(steps, "at_point")), "replacement needs its own primal");
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        var source = sequence(vector, floats(Shape.of(5), 1, 2, 3, 4, 5), floats(Shape.of(3), 6, 7, 8));
        var replacementLanes = new float[]{2, -1, 7, 9};
        var point = sequence(vector, floats(Shape.of(4), replacementLanes), floats(Shape.of(0)), floats(Shape.of(2), 3, 5));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            long[] start = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var enabled = HostValue.copyOf(active, new byte[]{1});
            var output = session.runValues(constant ? List.of(source, point, enabled) : List.of(source, point, enabled, index(0)));
            var rowMask = ((HostValue) ((SequenceValue) output.getFirst()).elements().getFirst()).toByteArray();
            var suffixMask = ((HostValue) output.get(1)).toByteArray();
            var same = new float[5];
            for (int i = 0; i < same.length; i++) {
                assertEquals(splitmix(97, start[1] + 11 + i) < 0, rowMask[i] != 0, backend);
                assertEquals(splitmix(19, start[1] + 19 + i) < 0, suffixMask[i] != 0, backend);
                if (rowMask[i] != 0 && suffixMask[i] != 0) same[i] = 4;
            }
            var changed = new float[4];
            for (int i = 0; i < changed.length; i++)
                if (replacementLanes[i] > 0 && splitmix(97, start[1] + 9 + i) < 0
                        && splitmix(19, start[1] + 15 + i) < 0) changed[i] = 4;
            gradients(output.get(2), floats(Shape.of(5), same), floats(Shape.of(3), 0, 0, 0));
            gradients(output.get(3), floats(Shape.of(4), changed), floats(Shape.of(0)), floats(Shape.of(2), 0, 0));
            long[] committed = {start[0], start[1] + 24};
            assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            // Only the replacement point is invalid. The original forward has already drawn.
            assertThrows(IllegalArgumentException.class, () -> session.runValues(constant
                    ? List.of(source, sequence(vector), enabled) : List.of(source, sequence(vector), enabled, index(0))), backend);
            assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void stochasticMappedSplitsUseTheSelectedTailAndTheForwardCursor() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var rows = new ValueType.Sequence(vector);
        var mask = new ValueType.Tensor(OnnxTensor.BOOL.descriptor(VARIABLE));
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var body = GraphProto.newBuilder().setName("sample_last_chunk")
                .addInput(OnnxValueTypes.port("item", vector))
                .addNode(node("SplitToSequence", "chunks", "item", "width"))
                .addNode(node("SequenceAt", "tail", "chunks", "last"))
                .addNode(node("Dropout", "value", "tail", "", "active").addOutput("kept").addAttribute(integer("seed", 37)))
                .addOutput(OnnxValueTypes.port("value", vector)).addOutput(OnnxValueTypes.port("kept", mask));
        var graph = GraphProto.newBuilder().setName("dropout_after_runtime_split")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(OnnxValueTypes.port("point", rows))
                .addInput(valueInfo("active", flag)).addInput(valueInfo("row", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInitializer(OnnxQuantizedTest.tensor("last", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addInitializer(OnnxQuantizedTest.tensor("width", OnnxTensor.INT64, SCALAR).addInt64Data(3))
                .addNode(node("SequenceMap", "mapped", "source").addOutput("masks").addAttribute(graph("body", body)))
                .addNode(node("SequenceAt", "selected", "mapped", "row"))
                .addNode(node("ReduceSum", "loss", "selected").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source"), List.of("row", "active"), List.of("at_source"), "source", "row", "active"))
                .addNode(gradient(List.of("source"), List.of("row", "active"), List.of("at_point"), "point", "row", "active"))
                .addOutput(OnnxValueTypes.port("masks", new ValueType.Sequence(mask)))
                .addOutput(OnnxValueTypes.port("at_source", rows)).addOutput(OnnxValueTypes.port("at_point", rows));
        var wire = directory.resolve("sampled-chunks.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var file = directory.resolve("sampled-chunks.synmodel");
        Artifacts.save(file, Onnx.read(wire));
        var model = Artifacts.load(file);
        var steps = model.program().structuredInference().orElseThrow().root().steps();
        assertFalse(containsRandomDraw(gradientKernel(steps, "at_source")));
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        var source = sequence(vector, floats(Shape.of(4), 2, 3, 5, 7), floats(Shape.of(5), 11, 13, 17, 19, 23));
        var point = sequence(vector, floats(Shape.of(6), 31, 37, 41, 43, 47, 53), floats(Shape.of(4), 59, 61, 67, 71));
        var active = HostValue.copyOf(flag, new byte[]{1});
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            long[] start = session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var output = session.runValues(List.of(source, point, active, index(-1)));
            var masks = ((SequenceValue) output.getFirst()).elements();
            assertArrayEquals(new byte[]{(byte) (splitmix(37, start[1]) < 0 ? 1 : 0)},
                    ((HostValue) masks.getFirst()).toByteArray(), backend);
            var actual = ((HostValue) masks.getLast()).toByteArray();
            assertArrayEquals(new byte[]{(byte) (splitmix(37, start[1] + 1) < 0 ? 1 : 0),
                    (byte) (splitmix(37, start[1] + 2) < 0 ? 1 : 0)}, actual, backend);
            gradients(output.get(1), floats(Shape.of(4), 0, 0, 0, 0),
                    floats(Shape.of(5), 0, 0, 0, 2 * actual[0], 2 * actual[1]));
            gradients(output.get(2), floats(Shape.of(6), 0, 0, 0, 0, 0, 0),
                    floats(Shape.of(4), 0, 0, 0, splitmix(37, start[1] + 3) < 0 ? 2 : 0));
            long[] committed = {start[0], start[1] + 3};
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(source, sequence(vector), active, index(-1))), backend);
            assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
        }
    }

    @Test void stochasticSequenceMapDifferentiatesDenseInputsAndSharedGainAcrossChangingChunks() throws Exception {
        var vector = OnnxTensor.FLOAT32.descriptor(VARIABLE);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var scalar = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var size = OnnxTensor.INT64.descriptor(SCALAR);
        var mask = OnnxTensor.BOOL.descriptor(VARIABLE);
        long seed = 211;
        var body = GraphProto.newBuilder().setName("sampled_chunk")
                .addInput(valueInfo("item", vector))
                .addNode(node("RandomUniform", "unused").addAttribute(AttributeProto.newBuilder().setName("shape")
                        .setType(AttributeType.INTS).addInts(1)))
                .addNode(node("Dropout", "sampled", "item", "", "enabled").addOutput("kept")
                        .addAttribute(integer("seed", seed)))
                .addNode(node("Mul", "scaled", "sampled", "gain"))
                .addNode(node("Mul", "squared", "scaled", "scaled"))
                .addOutput(valueInfo("squared", vector)).addOutput(valueInfo("kept", mask));
        var graph = GraphProto.newBuilder().setName("dense_coordinates_through_stochastic_chunks")
                .addInput(valueInfo("x", vector)).addInput(valueInfo("point", vector))
                .addInput(valueInfo("gain", scalar)).addInput(valueInfo("point_gain", scalar))
                .addInput(valueInfo("width", size)).addInput(valueInfo("point_width", size))
                .addInput(valueInfo("enabled", flag)).addInput(valueInfo("point_enabled", flag))
                .addNode(node("SplitToSequence", "chunks", "x", "width"))
                .addNode(node("SequenceMap", "mapped", "chunks").addOutput("kept_rows").addAttribute(graph("body", body)))
                .addNode(node("ConcatFromSequence", "values", "mapped").addAttribute(integer("axis", 0)))
                .addNode(node("ConcatFromSequence", "kept", "kept_rows").addAttribute(integer("axis", 0)))
                .addNode(node("ReduceSum", "loss", "values").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("x", "gain"), List.of("width", "enabled"), List.of("dx", "dg"),
                        "x", "gain", "width", "enabled"))
                .addNode(gradient(List.of("x", "gain"), List.of("width", "enabled"), List.of("point_dx", "point_dg"),
                        "point", "point_gain", "point_width", "point_enabled"))
                .addOutput(valueInfo("loss", scalar)).addOutput(valueInfo("kept", mask))
                .addOutput(valueInfo("dx", vector)).addOutput(valueInfo("dg", scalar))
                .addOutput(valueInfo("point_dx", vector)).addOutput(valueInfo("point_dg", scalar));
        var wire = directory.resolve("dense-gradient.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(wire, wire);
        var saved = directory.resolve("dense-gradient.synmodel");
        Artifacts.save(saved, Onnx.read(wire));
        var model = Artifacts.load(saved);
        var rng = model.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
        var input = new float[]{1, -2, 3, -4, 5};
        var point = new float[]{-3, 2, 4, 0, -1, 7, 9};
        var x = floats(Shape.of(input.length), input);
        var p = floats(Shape.of(point.length), point);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).compileInference()) {
            var initial = session.snapshot();
            var start = initial.data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            for (int modes : List.of(3, 1, 2)) {
                session.restore(initial);
                boolean enabled = (modes & 1) != 0, pointEnabled = (modes & 2) != 0;
                var active = HostValue.copyOf(flag, new byte[]{(byte) (enabled ? 1 : 0)});
                var replacementMode = HostValue.copyOf(flag, new byte[]{(byte) (pointEnabled ? 1 : 0)});
                var forward = sampledChunks(input, 2, 2, enabled, seed, start[1]);
                var replacement = sampledChunks(point, 3, 3, pointEnabled, seed, start[1]);
                var results = session.runValues(List.of(x, p, floats(SCALAR, 2), floats(SCALAR, 3),
                        index(2), index(3), active, replacementMode));
                verify(results.getFirst(), floats(SCALAR, forward.loss()));
                assertArrayEquals(forward.mask(), ((HostValue) results.get(1)).toByteArray(), backend);
                verify(results.get(2), floats(Shape.of(input.length), forward.dx()));
                verify(results.get(3), floats(SCALAR, forward.dg()));
                verify(results.get(4), floats(Shape.of(point.length), replacement.dx()));
                verify(results.get(5), floats(SCALAR, replacement.dg()));
                long[] committed = {start[0], start[1] + 3 + (enabled ? input.length : 0)};
                assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
                assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(x, p,
                        floats(SCALAR, 2), floats(SCALAR, 3), index(2), index(0), active, replacementMode)), backend);
                assertArrayEquals(committed, session.snapshot().data(rng.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED), backend);
            }
        }
    }

    private record SampledChunks(byte[] mask, float[] dx, float dg, float loss) {}

    private static SampledChunks sampledChunks(float[] input, int width, float gain, boolean enabled, long seed, long start) {
        var mask = new byte[input.length];
        var dx = new float[input.length];
        float squared = 0;
        for (int i = 0; i < input.length; i++) {
            // Before each chunk's Dropout there is one unrelated draw, even in inference mode.
            boolean kept = !enabled || splitmix(seed, start + i + i / width + 1) < 0;
            mask[i] = (byte) (kept ? 1 : 0);
            float factor = kept ? enabled ? 2 : 1 : 0;
            float sampled = input[i] * factor;
            squared += sampled * sampled;
            dx[i] = 2 * gain * gain * factor * factor * input[i];
        }
        return new SampledChunks(mask, dx, 2 * gain * squared, gain * gain * squared);
    }

    private static Graph gradientKernel(List<StructuredGraph.Step> steps, String output) {
        var unpack = steps.stream().filter(step -> step.outputs().stream().anyMatch(port -> port.name().equals(output)))
                .map(StructuredGraph.ValueOperation.class::cast).findFirst().orElseThrow();
        var packed = unpack.inputs().getLast();
        return steps.stream().filter(step -> step.outputs().stream().anyMatch(port -> port.name().equals(packed)))
                .map(StructuredGraph.Kernel.class::cast).findFirst().orElseThrow().graph().graph().graph();
    }

    private static boolean containsRandomDraw(Graph root) {
        var pending = new ArrayDeque<Graph>();
        pending.add(root);
        while (!pending.isEmpty()) for (var node : pending.removeLast().nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof StructuredOperation.DropoutWithMode
                        || p.operation() instanceof StructuredOperation.Dropout
                        || p.operation() instanceof StructuredOperation.RandomDraw
                        || p.operation() instanceof StructuredOperation.RandomUniform
                        || p.operation() instanceof StructuredOperation.RandomNormal -> { return true; }
                case GraphOperation.RuntimeIf choose -> {
                    pending.add(choose.whenTrue().graph());
                    pending.add(choose.whenFalse().graph());
                }
                case GraphOperation.If choose -> {
                    pending.add(choose.whenTrue().graph());
                    pending.add(choose.whenFalse().graph());
                }
                case GraphOperation.RuntimeLoop repeat -> pending.add(repeat.body().graph());
                case GraphOperation.While repeat -> {
                    pending.add(repeat.condition().graph());
                    pending.add(repeat.body().graph());
                }
                case GraphOperation.Scan scan -> pending.add(scan.body().graph());
                default -> { }
            }
        }
        return false;
    }

    @Test void staticallyInactiveDropoutInsideSequenceMapKeepsPortablePackedGradient() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var rows = new ValueType.Sequence(vector);
        var body = GraphProto.newBuilder().setName("no_draw")
                .addInput(OnnxValueTypes.port("item", vector))
                .addInitializer(OnnxQuantizedTest.tensor("disabled", OnnxTensor.BOOL, SCALAR).addInt32Data(0))
                .addNode(node("Dropout", "value", "item", "", "disabled"))
                .addNode(node("Mul", "squared", "value", "value"))
                .addOutput(OnnxValueTypes.port("squared", vector));
        var graph = GraphProto.newBuilder().setName("inactive_map_gradient")
                .addInput(OnnxValueTypes.port("source", rows)).addInput(OnnxValueTypes.port("point", rows))
                .addInput(valueInfo("position", OnnxTensor.INT64.descriptor(SCALAR)))
                .addNode(node("RandomUniform", "draw").addAttribute(AttributeProto.newBuilder().setName("shape")
                        .setType(AttributeType.INTS).addInts(3)))
                .addNode(node("SequenceMap", "mapped", "source").addAttribute(graph("body", body)))
                .addNode(node("SequenceAt", "row", "mapped", "position"))
                .addNode(node("ReduceSum", "loss", "row").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source"), List.of("position"), List.of("gradient"), "point", "position"))
                .addOutput(valueInfo("draw", OnnxTensor.FLOAT32.descriptor(Shape.of(3))))
                .addOutput(OnnxValueTypes.port("gradient", rows));
        eachCpu(graph, session -> {
            var original = sequence(vector, floats(Shape.of(2), 11, 13));
            var point = sequence(vector, floats(Shape.of(3), 4, -2, 7), floats(Shape.of(1), 5));
            var initial = session.snapshot();
            var slot = initial.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).findFirst().orElseThrow();
            var before = initial.data(slot.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            var values = session.runValues(List.of(original, point, index(-1)));
            gradients(values.getLast(), floats(Shape.of(3), 0, 0, 0), floats(Shape.of(1), 10));
            assertArrayEquals(new long[]{before[0], before[1] + 3},
                    session.snapshot().data(slot.name()).toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        });
    }

    @Test void differentiatesEveryMappedRowAfterLayoutChangingConcatenation() throws Exception {
        var matrix = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(
                OnnxValueTypes.unknown(), new io.github.pho001.synaptik.tensor.shape.StaticDimension(2))));
        var mapped = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(
                new io.github.pho001.synaptik.tensor.shape.StaticDimension(2), OnnxValueTypes.unknown())));
        var matrices = new ValueType.Sequence(matrix);
        var body = GraphProto.newBuilder().setName("scaled_row")
                .addInput(OnnxValueTypes.port("item", matrix))
                .addInput(valueInfo("gain", OnnxTensor.FLOAT32.descriptor(SCALAR)))
                .addNode(node("Mul", "scaled", "item", "gain"))
                .addNode(node("Transpose", "row", "scaled"))
                .addOutput(OnnxValueTypes.port("row", mapped));
        var graph = GraphProto.newBuilder().setName("runtime_map_concat")
                .addInput(OnnxValueTypes.port("source", matrices)).addInput(OnnxValueTypes.port("point", matrices))
                .addInput(valueInfo("scale", OnnxTensor.FLOAT32.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("weights", mapped))
                .addNode(node("SequenceMap", "rows", "source", "scale").addAttribute(graph("body", body)))
                .addNode(node("ConcatFromSequence", "joined", "rows").addAttribute(integer("axis", 1)))
                .addNode(node("Mul", "weighted", "joined", "weights"))
                .addNode(node("ReduceSum", "loss", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source", "scale"), List.of("weights"), List.of("d_source", "d_scale"),
                        "point", "scale", "weights"))
                .addOutput(OnnxValueTypes.port("d_source", matrices))
                .addOutput(valueInfo("d_scale", OnnxTensor.FLOAT32.descriptor(SCALAR)));
        eachCpu(graph, session -> {
            var before = sequence(matrix, floats(Shape.of(1, 2), 0, 0), floats(Shape.of(2, 2), 0, 0, 0, 0));
            var point = sequence(matrix, floats(Shape.of(1, 2), 1, 2), floats(Shape.of(2, 2), 3, 4, 5, 6));
            var result = session.runValues(List.of(before, point, floats(SCALAR, 3), floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6)));
            gradients(result.get(0), floats(Shape.of(1, 2), 3, 12), floats(Shape.of(2, 2), 6, 15, 9, 18));
            verify(result.get(1), floats(SCALAR, 86));
            var one = sequence(matrix, floats(Shape.of(2, 2), 1, 2, 3, 4));
            result = session.runValues(List.of(one, one, floats(SCALAR, 2), floats(Shape.of(2, 2), 7, 11, 13, 17)));
            gradients(result.get(0), floats(Shape.of(2, 2), 14, 26, 22, 34));
            verify(result.get(1), floats(SCALAR, 134));
        });
    }

    @Test void mapsNumericAdjointsWithoutReplayingAnIndependentTextOutput() throws Exception {
        var number = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR));
        var numbers = new ValueType.Sequence(number);
        var id = new ValueType.Tensor(OnnxTensor.INT64.descriptor(SCALAR));
        var ids = new ValueType.Sequence(id);
        var text = new ValueType.Text(SCALAR);
        var body = GraphProto.newBuilder().setName("scaled_and_tagged")
                .addInput(OnnxValueTypes.port("item", number)).addInput(OnnxValueTypes.port("gain", number))
                .addInput(OnnxValueTypes.port("unused_id", id))
                .addInput(OnnxValueTypes.port("tag", text))
                .addNode(node("Mul", "value", "item", "gain"))
                .addOutput(OnnxValueTypes.port("value", number)).addOutput(OnnxValueTypes.port("tag", text));
        var graph = GraphProto.newBuilder().setName("map_with_text_and_numeric_gradient")
                .addInput(OnnxValueTypes.port("source", numbers)).addInput(OnnxValueTypes.port("point", numbers))
                .addInput(OnnxValueTypes.port("ids", ids)).addInput(OnnxValueTypes.port("ids_at", ids))
                .addInput(OnnxValueTypes.port("scale", number)).addInput(OnnxValueTypes.port("gain_at", number))
                .addInput(OnnxValueTypes.port("label", text))
                .addNode(node("SequenceMap", "rows", "source", "scale", "ids", "label")
                        .addOutput("tags").addAttribute(graph("body", body)))
                .addNode(node("ConcatFromSequence", "stacked", "rows").addAttribute(integer("axis", 0))
                        .addAttribute(integer("new_axis", 1)))
                .addNode(node("Mul", "squares", "stacked", "stacked"))
                .addNode(node("ReduceSum", "loss", "squares").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("scale"), List.of("source", "ids"), List.of("d_scale"), "gain_at", "point", "ids_at"))
                .addOutput(OnnxValueTypes.port("d_scale", number))
                .addOutput(OnnxValueTypes.port("tags", new ValueType.Sequence(text)));
        eachCpu(graph, session -> {
            var source = sequence(number, floats(SCALAR, 2), floats(SCALAR, -1));
            var point = sequence(number, floats(SCALAR, 5), floats(SCALAR, 7), floats(SCALAR, 11));
            var label = StringTensorValue.of(SCALAR, List.of("řádek\0雪"));
            var originalIds = sequence(id, index(13), index(17));
            var newIds = sequence(id, index(19), index(23), index(29));
            var scale = floats(SCALAR, 5);
            var scaleAt = floats(SCALAR, 3);
            var results = session.runValues(List.of(source, point, originalIds, newIds, scale, scaleAt, label));
            verify(results.getFirst(), floats(SCALAR, 1170));
            var tags = ((SequenceValue) results.getLast()).elements();
            assertEquals(List.of(label.strings(), label.strings()),
                    tags.stream().map(member -> ((StringTensorValue) member).strings()).toList());
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(source, point, originalIds, originalIds, scale, scaleAt, label)));
        });
    }

    @Test void sequenceMapUsesLogicalByteColumnsWithoutDifferentiatingTheirValues() throws Exception {
        var number = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR));
        var numbers = new ValueType.Sequence(number);
        var id = new ValueType.Tensor(OnnxTensor.UINT8.descriptor(SCALAR));
        var ids = new ValueType.Sequence(id);
        var body = GraphProto.newBuilder().setName("weighted_rows")
                .addInput(OnnxValueTypes.port("value", number)).addInput(OnnxValueTypes.port("byte_gain", id))
                .addNode(node("Cast", "gain", "byte_gain").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("Mul", "weighted", "value", "gain")).addOutput(OnnxValueTypes.port("weighted", number));
        var graph = GraphProto.newBuilder().setName("logical_signature_at_replacement_point")
                .addInput(OnnxValueTypes.port("source", numbers)).addInput(OnnxValueTypes.port("point", numbers))
                .addInput(OnnxValueTypes.port("gains", ids)).addInput(OnnxValueTypes.port("at_gain", ids))
                .addNode(node("SequenceMap", "rows", "source", "gains").addAttribute(graph("body", body)))
                .addNode(node("ConcatFromSequence", "stacked", "rows").addAttribute(integer("axis", 0))
                        .addAttribute(integer("new_axis", 1)))
                .addNode(node("Mul", "squares", "stacked", "stacked"))
                .addNode(node("ReduceSum", "loss", "squares").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source"), List.of("gains"), List.of("dx"), "point", "at_gain"))
                .addOutput(OnnxValueTypes.port("dx", numbers));
        eachCpu(graph, session -> {
            var source = sequence(number, floats(SCALAR, 2), floats(SCALAR, -1));
            var point = sequence(number, floats(SCALAR, 2), floats(SCALAR, 3), floats(SCALAR, 1));
            java.util.function.IntFunction<HostValue> lane = code -> HostValue.copyOf(id.descriptor(),
                    java.lang.foreign.MemorySegment.ofArray(new int[]{code}));
            var original = sequence(id, lane.apply(13), lane.apply(17));
            var replacement = sequence(id, lane.apply(1), lane.apply(2), lane.apply(255));
            gradients(session.runValues(List.of(source, point, original, replacement)).getFirst(),
                    floats(SCALAR, 4), floats(SCALAR, 24), floats(SCALAR, 130050));
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(source, point, original, original)));
        });
    }

    @Test void stacksAllRowsAfterRuntimeSplitsWithAnIntegralSequenceArgument() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var vectors = new ValueType.Sequence(vector);
        var integer = new ValueType.Tensor(OnnxTensor.INT32.descriptor(SCALAR));
        var widths = new ValueType.Sequence(integer);
        var body = GraphProto.newBuilder().setName("partition_row")
                .addInput(OnnxValueTypes.port("item", vector)).addInput(OnnxValueTypes.port("width", integer))
                .addInitializer(OnnxQuantizedTest.tensor("last", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addNode(node("SplitToSequence", "pieces", "item", "width"))
                .addNode(node("SequenceAt", "tail", "pieces", "last"))
                .addOutput(OnnxValueTypes.port("tail", vector));
        var weightsShape = Shape.of(1, 2);
        var graph = GraphProto.newBuilder().setName("runtime_map_stacked_splits")
                .addInput(OnnxValueTypes.port("source", vectors)).addInput(OnnxValueTypes.port("widths", widths))
                .addInitializer(OnnxQuantizedTest.tensor("weights", OnnxTensor.FLOAT32, weightsShape).addFloatData(3).addFloatData(7))
                .addNode(node("SequenceMap", "rows", "source", "widths").addAttribute(graph("body", body)))
                .addNode(node("ConcatFromSequence", "stacked", "rows").addAttribute(integer("axis", 1)).addAttribute(integer("new_axis", 1)))
                .addNode(node("Mul", "weighted", "stacked", "weights"))
                .addNode(node("ReduceSum", "loss", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("source"), List.of("widths"), List.of("derivative"), "source", "widths"))
                .addOutput(OnnxValueTypes.port("derivative", vectors));
        eachCpu(graph, session -> {
            var source = sequence(vector, floats(Shape.of(3), 2, 3, 5), floats(Shape.of(4), 7, 11, 13, 17));
            var spec = sequence(integer, HostValue.ints(SCALAR, 2), HostValue.ints(SCALAR, 3));
            gradients(session.runValues(List.of(source, spec)).getFirst(), floats(Shape.of(3), 0, 0, 3), floats(Shape.of(4), 0, 0, 0, 7));
            var extra = sequence(integer, HostValue.ints(SCALAR, 2), HostValue.ints(SCALAR, 3), HostValue.ints(SCALAR, 1));
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(source, extra)));
        });
    }

    @Test void differentiatesEditedSequenceCarriesAndAnInterdependentTensorCarry() throws Exception {
        var append = GraphProto.newBuilder().setName("reinsert")
                .addNode(node("Mul", "replacement", "value", "gain"))
                .addNode(node("SequenceInsert", "inserted", "rest", "replacement"))
                .addOutput(OnnxValueTypes.port("inserted", SEQUENCE));
        var drop = GraphProto.newBuilder().setName("drop")
                .addNode(node("Identity", "kept", "rest")).addOutput(OnnxValueTypes.port("kept", SEQUENCE));
        var f32 = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var i64 = OnnxTensor.INT64.descriptor(SCALAR);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var vectors = new ValueType.Sequence(vector);
        var body = GraphProto.newBuilder().setName("edit_carried_sequence")
                .addInput(valueInfo("i", i64)).addInput(valueInfo("cond", bool))
                .addInput(OnnxValueTypes.port("items", SEQUENCE)).addInput(valueInfo("acc", f32))
                .addNode(node("SequenceAt", "first", "items", "zero"))
                .addNode(node("ReduceSum", "value", "first").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "total", "acc", "value"))
                .addNode(node("SequenceErase", "rest", "items", "zero"))
                .addNode(node("If", "next", "reinsert").addAttribute(graph("then_branch", append)).addAttribute(graph("else_branch", drop)))
                .addNode(node("Less", "more", "i", "stop"))
                .addOutput(valueInfo("more", bool)).addOutput(OnnxValueTypes.port("next", SEQUENCE))
                .addOutput(valueInfo("total", f32));
        var graph = GraphProto.newBuilder().setName("runtime_loop_sequence_gradient")
                .addInput(OnnxValueTypes.port("source", vectors)).addInput(valueInfo("gain", f32))
                .addInput(valueInfo("limit", i64)).addInput(valueInfo("stop", i64)).addInput(valueInfo("reinsert", bool))
                .addInitializer(OnnxQuantizedTest.tensor("zero", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addInitializer(OnnxQuantizedTest.tensor("last", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addInitializer(OnnxQuantizedTest.tensor("start", OnnxTensor.FLOAT32, SCALAR).addFloatData(0))
                .addInitializer(OnnxQuantizedTest.tensor("go", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Loop", "sequence", "limit", "go", "source", "start").addOutput("sum").addAttribute(graph("body", body)))
                .addNode(node("SequenceAt", "selected", "sequence", "last"))
                .addNode(node("ReduceSum", "selected_sum", "selected").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "loss", "selected_sum", "sum"))
                .addNode(gradient(List.of("source", "gain"), List.of("limit", "stop", "reinsert"), List.of("d_source", "d_gain"),
                        "source", "gain", "limit", "stop", "reinsert"))
                .addOutput(OnnxValueTypes.port("d_source", vectors)).addOutput(valueInfo("d_gain", f32));
        eachCpu(graph, session -> {
            var source = sequence(vector, floats(Shape.of(2), 2, 3), floats(Shape.of(1), 7), floats(Shape.of(2), 11, 13));
            var gain = floats(SCALAR, 5);
            var yes = HostValue.copyOf(bool, new byte[]{1});
            var no = HostValue.copyOf(bool, new byte[]{0});
            var result = session.runValues(List.of(source, gain, index(5), index(1), yes));
            gradients(result.get(0), floats(Shape.of(2), 1, 1), floats(Shape.of(1), 6), floats(Shape.of(2), 0, 0));
            verify(result.get(1), floats(SCALAR, 7));
            result = session.runValues(List.of(source, gain, index(5), index(1), no));
            gradients(result.get(0), floats(Shape.of(2), 1, 1), floats(Shape.of(1), 1), floats(Shape.of(2), 1, 1));
            verify(result.get(1), floats(SCALAR, 0));
            result = session.runValues(List.of(source, gain, index(0), index(1), yes));
            gradients(result.get(0), floats(Shape.of(2), 0, 0), floats(Shape.of(1), 0), floats(Shape.of(2), 1, 1));
            verify(result.get(1), floats(SCALAR, 0));
            // The fourth iteration consumes a scalar inserted into the initially rank-one sequence.
            result = session.runValues(List.of(source, gain, index(7), index(3), yes));
            gradients(result.get(0), floats(Shape.of(2), 31, 31), floats(Shape.of(1), 1), floats(Shape.of(2), 1, 1));
            verify(result.get(1), floats(SCALAR, 55));
        });
    }

    @Test void followsOnlyTheSelectedSequenceConsumerInsideIf() throws Exception {
        var vector = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(VARIABLE));
        var vectors = new ValueType.Sequence(vector);
        var f32 = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var join = GraphProto.newBuilder().setName("all_members")
                .addNode(node("ConcatFromSequence", "joined", "source").addAttribute(integer("axis", 0)));
        squaredLoss(join, "joined");
        join.addOutput(valueInfo("loss", f32));
        var select = GraphProto.newBuilder().setName("only_last")
                .addInitializer(OnnxQuantizedTest.tensor("last", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addNode(node("SequenceAt", "selected", "source", "last"));
        squaredLoss(select, "selected");
        select.addOutput(valueInfo("loss", f32));
        var graph = GraphProto.newBuilder().setName("sequence_consumers")
                .addInput(OnnxValueTypes.port("source", vectors)).addInput(valueInfo("all", bool))
                .addNode(node("If", "loss", "all").addAttribute(graph("then_branch", join)).addAttribute(graph("else_branch", select)))
                .addNode(gradient(List.of("source"), List.of("all"), List.of("derivative"), "source", "all"))
                .addOutput(OnnxValueTypes.port("derivative", vectors));
        eachCpu(graph, session -> {
            var source = sequence(vector, floats(Shape.of(2), 2, 3), floats(Shape.of(1), 5));
            var result = session.runValues(List.of(source, HostValue.copyOf(bool, new byte[]{1})));
            gradients(result.getFirst(), floats(Shape.of(2), 4, 6), floats(Shape.of(1), 10));
            result = session.runValues(List.of(source, HostValue.copyOf(bool, new byte[]{0})));
            gradients(result.getFirst(), floats(Shape.of(2), 0, 0), floats(Shape.of(1), 10));
        });
    }

    @Test void gradientSelectsOnlyTheRequestedMemberOfAnEditedConditionalSequence() throws Exception {
        var type = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var i64 = OnnxTensor.INT64.descriptor(SCALAR);
        var scalarSequence = new ValueType.Sequence(new ValueType.Tensor(type));
        var positive = GraphProto.newBuilder().setName("triple")
                .addInitializer(OnnxQuantizedTest.tensor("factor", OnnxTensor.FLOAT32, SCALAR).addFloatData(3))
                .addNode(node("Mul", "scaled", "x", "factor"))
                .addNode(node("SequenceConstruct", "seq", "scaled"))
                .addOutput(OnnxValueTypes.port("seq", scalarSequence));
        var negative = GraphProto.newBuilder().setName("sevenfold")
                .addInitializer(OnnxQuantizedTest.tensor("factor", OnnxTensor.FLOAT32, SCALAR).addFloatData(7))
                .addNode(node("Mul", "scaled", "x", "factor"))
                .addNode(node("SequenceConstruct", "seq", "scaled"))
                .addOutput(OnnxValueTypes.port("seq", scalarSequence));
        var graph = GraphProto.newBuilder().setName("edited_conditional_sequence")
                .addInput(valueInfo("x", type)).addInput(valueInfo("choose", bool)).addInput(valueInfo("index", i64))
                .addNode(node("If", "base", "choose").addAttribute(graph("then_branch", positive))
                        .addAttribute(graph("else_branch", negative)))
                .addNode(node("Sqrt", "inserted", "x"))
                .addNode(node("SequenceInsert", "edited", "base", "inserted"))
                .addNode(node("SequenceAt", "loss", "edited", "index"))
                .addNode(gradient(List.of("x"), List.of("choose", "index"), List.of("dx"), "x", "choose", "index"))
                .addOutput(valueInfo("dx", type));
        eachCpu(graph, session -> {
            var yes = HostValue.copyOf(bool, new byte[]{1});
            var no = HostValue.copyOf(bool, new byte[]{0});
            verify(session.runValues(List.of(floats(SCALAR, 0), yes, index(0))).getFirst(), floats(SCALAR, 3));
            verify(session.runValues(List.of(floats(SCALAR, 0), no, index(0))).getFirst(), floats(SCALAR, 7));
            verify(session.runValues(List.of(floats(SCALAR, 4), no, index(-1))).getFirst(), floats(SCALAR, .25f));
        });
    }

    @Test void differentiatesRankVaryingSequenceMapAndLeavesTheEmptyBranchLazy() throws Exception {
        var f32 = OnnxTensor.FLOAT32.descriptor(SCALAR);
        var i64 = OnnxTensor.INT64.descriptor(SCALAR);
        var map = GraphProto.newBuilder().setName("scale_member")
                .addInput(OnnxValueTypes.port("member", RAGGED)).addInput(valueInfo("factor", f32))
                .addNode(node("Mul", "scaled", "member", "factor")).addOutput(OnnxValueTypes.port("scaled", RAGGED));
        var nonempty = GraphProto.newBuilder().setName("stack_first")
                .addNode(node("SequenceAt", "first", "mapped", "zero"))
                .addNode(node("SequenceConstruct", "pair", "first", "first"))
                .addNode(node("ConcatFromSequence", "stacked", "pair")
                        .addAttribute(integer("axis", -1)).addAttribute(integer("new_axis", 1)))
                .addNode(node("ReduceSum", "total", "stacked").addAttribute(integer("keepdims", 0)))
                .addOutput(valueInfo("total", f32));
        var empty = GraphProto.newBuilder().setName("empty_map_loss")
                .addNode(node("Mul", "square", "gain", "gain")).addOutput(valueInfo("square", f32));
        var graph = GraphProto.newBuilder().setName("rank_varying_map")
                .addInput(OnnxValueTypes.port("source", SEQUENCE)).addInput(valueInfo("gain", f32))
                .addInitializer(OnnxQuantizedTest.tensor("zero", OnnxTensor.INT64, i64.shape()).addInt64Data(0))
                .addNode(node("SequenceMap", "mapped", "source", "gain").addAttribute(graph("body", map)))
                .addNode(node("SequenceLength", "count", "mapped"))
                .addNode(node("Greater", "has_items", "count", "zero"))
                .addNode(node("If", "loss", "has_items")
                        .addAttribute(graph("then_branch", nonempty)).addAttribute(graph("else_branch", empty)))
                .addNode(gradient(List.of("source", "gain"), List.of(), List.of("d_source", "d_gain"), "source", "gain"))
                .addOutput(OnnxValueTypes.port("d_source", SEQUENCE)).addOutput(valueInfo("d_gain", f32));
        eachCpu(graph, session -> {
            var gain = floats(SCALAR, 3);
            var scalar = floats(SCALAR, 2);
            var vector = floats(Shape.of(2), 5, 7);
            var result = session.runValues(List.of(sequence(RAGGED, scalar, vector), gain));
            gradients(result.getFirst(), floats(SCALAR, 6), floats(Shape.of(2), 0, 0));
            verify(result.getLast(), floats(SCALAR, 4));
            result = session.runValues(List.of(sequence(RAGGED, vector, scalar), gain));
            gradients(result.getFirst(), floats(Shape.of(2), 6, 6), floats(SCALAR, 0));
            verify(result.getLast(), floats(SCALAR, 24));
            result = session.runValues(List.of(sequence(RAGGED), gain));
            gradients(result.getFirst());
            verify(result.getLast(), floats(SCALAR, 6));
        });
    }

    @Test void differentiatesAnOptionalSequenceCarryFromAbsentAndPresentInitialStates() throws Exception {
        var scalar = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR));
        var scalars = new ValueType.Sequence(scalar);
        var optional = new ValueType.OptionalValue(scalars);
        var bool = OnnxTensor.BOOL.descriptor(SCALAR);
        var step = GraphProto.newBuilder().setName("scale_last")
                .addNode(node("OptionalGetElement", "items", "carry"))
                .addNode(node("SequenceAt", "last_item", "items", "last"))
                .addNode(node("Mul", "scaled", "last_item", "gain"))
                .addNode(node("SequenceInsert", "extended", "items", "scaled"))
                .addNode(node("Optional", "filled", "extended"))
                .addOutput(OnnxValueTypes.port("filled", optional));
        var initialize = GraphProto.newBuilder().setName("initialize_sequence")
                .addNode(node("Optional", "filled", "source"))
                .addOutput(OnnxValueTypes.port("filled", optional));
        var body = GraphProto.newBuilder().setName("optional_sequence_body")
                .addInput(valueInfo("iteration", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(valueInfo("cond", bool)).addInput(OnnxValueTypes.port("carry", optional))
                .addNode(node("OptionalHasElement", "has_carry", "carry"))
                .addNode(node("If", "next", "has_carry")
                        .addAttribute(graph("then_branch", step)).addAttribute(graph("else_branch", initialize)))
                .addOutput(valueInfo("cond", bool)).addOutput(OnnxValueTypes.port("next", optional));
        var mapped = GraphProto.newBuilder().setName("twice_the_item")
                .addInput(OnnxValueTypes.port("item", scalar))
                .addNode(node("Add", "twice", "item", "item"))
                .addOutput(OnnxValueTypes.port("twice", scalar));
        var present = GraphProto.newBuilder().setName("loss_from_last")
                .addNode(node("OptionalGetElement", "items", "result"))
                .addNode(node("SequenceMap", "mapped", "items").addAttribute(graph("body", mapped)))
                .addNode(node("SequenceAt", "selected", "mapped", "last"))
                .addOutput(OnnxValueTypes.port("selected", scalar));
        var absent = GraphProto.newBuilder().setName("loss_without_sequence")
                .addNode(node("Mul", "squared_gain", "gain", "gain"))
                .addOutput(OnnxValueTypes.port("squared_gain", scalar));
        var graph = GraphProto.newBuilder().setName("optional_sequence_adjoint")
                .addInput(OnnxValueTypes.port("initial", optional)).addInput(OnnxValueTypes.port("source", scalars))
                .addInput(OnnxValueTypes.port("point", optional))
                .addInput(OnnxValueTypes.port("gain", scalar))
                .addInput(valueInfo("limit", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInitializer(OnnxQuantizedTest.tensor("last", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addInitializer(OnnxQuantizedTest.tensor("go", OnnxTensor.BOOL, SCALAR).addInt32Data(1))
                .addNode(node("Loop", "result", "limit", "go", "initial").addAttribute(graph("body", body)))
                .addNode(node("OptionalHasElement", "has_result", "result"))
                .addNode(node("If", "loss", "has_result")
                        .addAttribute(graph("then_branch", present)).addAttribute(graph("else_branch", absent)))
                .addNode(gradient(List.of("source", "gain"), List.of("limit", "initial"), List.of("d_source", "d_gain"),
                        "source", "gain", "limit", "point"))
                .addOutput(OnnxValueTypes.port("d_source", scalars)).addOutput(OnnxValueTypes.port("d_gain", scalar));
        eachCpu(graph, session -> {
            var empty = OptionalValue.empty(scalars);
            var filled = OptionalValue.of(scalars, sequence(scalar, floats(SCALAR, 11)));
            var source = sequence(scalar, floats(SCALAR, 2), floats(SCALAR, 7));
            var gain = floats(SCALAR, 3);
            var values = session.runValues(List.of(filled, source, empty, gain, index(0)));
            gradients(values.get(0), floats(SCALAR, 0), floats(SCALAR, 0));
            verify(values.get(1), floats(SCALAR, 6));
            values = session.runValues(List.of(filled, source, empty, gain, index(3)));
            gradients(values.get(0), floats(SCALAR, 0), floats(SCALAR, 18));
            verify(values.get(1), floats(SCALAR, 84));
            values = session.runValues(List.of(empty, source, filled, gain, index(1)));
            gradients(values.get(0), floats(SCALAR, 0), floats(SCALAR, 0));
            verify(values.get(1), floats(SCALAR, 22));
            var presentEmpty = OptionalValue.of(scalars, sequence(scalar));
            assertThrows(IllegalArgumentException.class,
                    () -> session.runValues(List.of(filled, source, presentEmpty, gain, index(0))));
        });
    }

    @Test void optionalTensorDerivativeUsesReplacementPresenceAndActualPayloadRank() throws Exception {
        var scalar = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR));
        var tensor = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(Shape.unranked()));
        var maybe = new ValueType.OptionalValue(tensor);
        var text = new ValueType.Text(SCALAR);
        var yes = GraphProto.newBuilder().setName("weighted_optional_tensor")
                .addNode(node("OptionalGetElement", "member", "original"))
                .addNode(node("ReduceSum", "sum", "member").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "weighted", "sum", "gain"))
                .addNode(node("Identity", "copied", "label"))
                .addOutput(OnnxValueTypes.port("weighted", scalar)).addOutput(OnnxValueTypes.port("copied", text));
        var no = GraphProto.newBuilder().setName("absent_optional_tensor")
                .addNode(node("Mul", "square", "gain", "gain"))
                .addNode(node("Identity", "copied", "label"))
                .addOutput(OnnxValueTypes.port("square", scalar)).addOutput(OnnxValueTypes.port("copied", text));
        var graph = GraphProto.newBuilder().setName("optional_tensor_adjoint")
                .addInput(OnnxValueTypes.port("original", maybe))
                .addInput(OnnxValueTypes.port("point", maybe))
                .addInput(OnnxValueTypes.port("gain", scalar))
                .addInput(OnnxValueTypes.port("label", text))
                .addNode(node("OptionalHasElement", "present", "original"))
                .addNode(node("If", "loss", "present").addOutput("preserved_label")
                        .addAttribute(graph("then_branch", yes)).addAttribute(graph("else_branch", no)))
                .addNode(gradient(List.of("gain"), List.of("original", "label"), List.of("dx"), "gain", "point", "label"))
                .addOutput(OnnxValueTypes.port("loss", scalar)).addOutput(OnnxValueTypes.port("preserved_label", text))
                .addOutput(OnnxValueTypes.port("dx", scalar));
        eachCpu(graph, session -> {
            var absent = OptionalValue.empty(tensor);
            var scalarValue = OptionalValue.of(tensor, floats(SCALAR, -2));
            var matrix = OptionalValue.of(tensor, floats(Shape.of(2, 2), 2, -3, 7, 11));
            var empty = OptionalValue.of(tensor, floats(Shape.of(0, 3)));
            var gain = floats(SCALAR, 3);
            var label = StringTensorValue.of(SCALAR, List.of("not a cotangent"));
            var values = session.runValues(List.of(absent, matrix, gain, label));
            verify(values.getFirst(), floats(SCALAR, 9));
            verify(values.getLast(), floats(SCALAR, 17));
            assertEquals(label.strings(), ((StringTensorValue) values.get(1)).strings());
            values = session.runValues(List.of(matrix, absent, gain, label));
            verify(values.getFirst(), floats(SCALAR, 51));
            verify(values.getLast(), floats(SCALAR, 6));
            values = session.runValues(List.of(matrix, scalarValue, gain, label));
            verify(values.getLast(), floats(SCALAR, -2));
            values = session.runValues(List.of(matrix, empty, gain, label));
            verify(values.getLast(), floats(SCALAR, 0));
        });
    }

    @Test void differentiatesDirectUnwrapAfterAnOptionalTensorLoopWithAnIndependentTextCarry() throws Exception {
        var scalar = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR));
        var maybe = new ValueType.OptionalValue(scalar);
        var text = new ValueType.Text(SCALAR);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var step = GraphProto.newBuilder().setName("scale_present_state")
                .addNode(node("OptionalGetElement", "previous", "state"))
                .addNode(node("Mul", "product", "previous", "gain"))
                .addNode(node("Optional", "next", "product"))
                .addOutput(OnnxValueTypes.port("next", maybe));
        var init = GraphProto.newBuilder().setName("initialize_absent_state")
                .addNode(node("Optional", "next", "gain")).addOutput(OnnxValueTypes.port("next", maybe));
        var body = GraphProto.newBuilder().setName("optional_tensor_state")
                .addInput(valueInfo("i", OnnxTensor.INT64.descriptor(SCALAR))).addInput(valueInfo("active", flag))
                .addInput(OnnxValueTypes.port("state", maybe))
                .addInput(OnnxValueTypes.port("tag", text))
                .addNode(node("OptionalHasElement", "has_state", "state"))
                .addNode(node("If", "next", "has_state")
                        .addAttribute(graph("then_branch", step)).addAttribute(graph("else_branch", init)))
                .addOutput(valueInfo("active", flag)).addOutput(OnnxValueTypes.port("next", maybe))
                .addOutput(OnnxValueTypes.port("tag", text));
        var graph = GraphProto.newBuilder().setName("direct_optional_loop_adjoint")
                .addInput(OnnxValueTypes.port("original", maybe)).addInput(OnnxValueTypes.port("point", maybe))
                .addInput(OnnxValueTypes.port("gain", scalar))
                .addInput(valueInfo("limit", OnnxTensor.INT64.descriptor(SCALAR)))
                .addInput(OnnxValueTypes.port("label", text))
                .addNode(node("Loop", "final", "limit", "", "original", "label").addOutput("final_label").addAttribute(graph("body", body)))
                .addNode(node("OptionalGetElement", "loss", "final"))
                .addNode(gradient(List.of("gain"), List.of("original", "limit", "label"), List.of("dx"), "gain", "point", "limit", "label"))
                .addOutput(OnnxValueTypes.port("dx", scalar));
        eachCpu(graph, session -> {
            var absent = OptionalValue.empty(scalar);
            var seed = OptionalValue.of(scalar, floats(SCALAR, 5));
            var gain = floats(SCALAR, 2);
            var label = StringTensorValue.of(SCALAR, List.of("unchanged"));
            verify(session.runValues(List.of(seed, absent, gain, index(3), label)).getFirst(), floats(SCALAR, 12));
            verify(session.runValues(List.of(absent, seed, gain, index(3), label)).getFirst(), floats(SCALAR, 60));
            verify(session.runValues(List.of(seed, seed, gain, index(0), label)).getFirst(), floats(SCALAR, 0));
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(seed, absent, gain, index(0), label)));
        });
    }

    @Test void packedBranchRejectsReadingAbsentSequenceAtTheReplacementPointButKeepsOtherBranchLazy() throws Exception {
        var scalar = new ValueType.Tensor(OnnxTensor.FLOAT32.descriptor(SCALAR));
        var list = new ValueType.Sequence(scalar);
        var optional = new ValueType.OptionalValue(list);
        var flag = OnnxTensor.BOOL.descriptor(SCALAR);
        var yes = GraphProto.newBuilder().setName("required_sequence")
                .addNode(node("OptionalGetElement", "items", "base"))
                .addNode(node("SequenceLength", "length", "items"))
                .addNode(node("Cast", "weight", "length").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addOutput(OnnxValueTypes.port("weight", scalar));
        var no = GraphProto.newBuilder().setName("fallback_weight")
                .addInitializer(OnnxQuantizedTest.tensor("fallback", OnnxTensor.FLOAT32, SCALAR).addFloatData(7))
                .addNode(node("Constant", "offset").addAttribute(AttributeProto.newBuilder().setName("value_float")
                        .setType(AttributeType.FLOAT).setF(-2f)))
                .addNode(node("Add", "weight", "fallback", "offset")).addOutput(OnnxValueTypes.port("weight", scalar));
        var graph = GraphProto.newBuilder().setName("checked_packed_optional")
                .addInput(OnnxValueTypes.port("base", optional)).addInput(OnnxValueTypes.port("point", optional))
                .addInput(OnnxValueTypes.port("x", scalar)).addInput(valueInfo("enter", flag))
                .addInitializer(OnnxQuantizedTest.tensor("fallback", OnnxTensor.FLOAT32, SCALAR).addFloatData(99))
                .addNode(node("If", "factor", "enter").addAttribute(graph("then_branch", yes)).addAttribute(graph("else_branch", no)))
                .addNode(node("Mul", "square", "x", "x")).addNode(node("Mul", "loss", "square", "factor"))
                .addNode(gradient(List.of("x"), List.of("base", "enter"), List.of("derivative"), "x", "point", "enter"))
                .addOutput(OnnxValueTypes.port("derivative", scalar));
        eachCpu(graph, session -> {
            var present = OptionalValue.of(list, sequence(scalar, floats(SCALAR, 1), floats(SCALAR, 2)));
            var empty = OptionalValue.of(list, sequence(scalar));
            var absent = OptionalValue.empty(list);
            var enabled = HostValue.copyOf(flag, new byte[]{1});
            var disabled = HostValue.copyOf(flag, new byte[]{0});
            var x = floats(SCALAR, 3);
            verify(session.runValues(List.of(present, present, x, enabled)).getFirst(), floats(SCALAR, 12));
            verify(session.runValues(List.of(present, empty, x, enabled)).getFirst(), floats(SCALAR, 0));
            verify(session.runValues(List.of(present, absent, x, disabled)).getFirst(), floats(SCALAR, 30));
            assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(present, absent, x, enabled)));
        });
    }

    private static AttributeProto.Builder graph(String name, GraphProto.Builder body) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(body);
    }

    private static AttributeProto.Builder names(String name, List<String> values) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS)
                .addAllStrings(values.stream().map(ByteString::copyFromUtf8).toList());
    }

    private ModelArtifact loadNative(GraphProto.Builder graph) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var artifact = directory.resolve("native.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        return Artifacts.load(artifact);
    }

    private void eachCpu(GraphProto.Builder graph, Consumer<InferenceSession> check) throws Exception {
        var nativeModel = loadNative(graph);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, nativeModel, Onnx.WeightStorage.AUTO);
        var imported = Onnx.read(exported);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    check.accept(session);
                } catch (AssertionError failure) {
                    throw new AssertionError(backend + (model == nativeModel ? " native" : " ONNX") + ": " + failure.getMessage(), failure);
                }
        }
    }

    private static SequenceValue sequence(ValueType element, HostValue... members) { return SequenceValue.of(element, List.of(members)); }
    private static HostValue index(long value) { return HostValue.longs(SCALAR, value); }
    private static HostValue floats(Shape shape, float... values) { return HostValue.floats(shape, values); }

    private static void gradients(Value actual, HostValue... expected) {
        var members = ((SequenceValue) actual).elements();
        assertEquals(expected.length, members.size());
        for (int i = 0; i < expected.length; i++) verify(members.get(i), expected[i]);
    }

    private static void verify(Value actual, HostValue expected) {
        var host = (HostValue) actual;
        assertEquals(expected.descriptor(), host.descriptor());
        assertArrayEquals(expected.toFloatArray(), host.toFloatArray(), 0f, () -> java.util.Arrays.toString(host.toFloatArray()));
    }
}
