package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.artifact.ValueUpdateOps;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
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
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.PadMode;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeUpdatesTest {
    @TempDir Path directory;

    @Test void legacySplitSupportsLengthsIncludingAnEmptyPartAndImplicitEqualParts() throws Exception {
        var input = strings(Shape.of(2, 4), "α", "b", "c", "d", "ε", "f", "g", "h");
        var graph = graph("legacy_split", List.of("x"), List.of(input))
                .addNode(node("Split", List.of("first", "empty", "tail"), "x")
                        .addAttribute(OnnxExport.integer("axis", -1))
                        .addAttribute(AttributeProto.newBuilder().setName("split").setType(AttributeType.INTS)
                                .addAllInts(List.of(1L, 0L, 3L))))
                .addNode(node("Split", List.of("top", "bottom"), "x"))
                .addOutput(textPort("first", 2, 1)).addOutput(textPort("empty", 2, 0)).addOutput(textPort("tail", 2, 3))
                .addOutput(textPort("top", 1, 4)).addOutput(textPort("bottom", 1, 4));
        check(roundTrip(graph, 11), List.of(input), values -> {
            assertText(values.get(0), Shape.of(2, 1), "α", "ε");
            assertText(values.get(1), Shape.of(2, 0));
            assertText(values.get(2), Shape.of(2, 3), "b", "c", "d", "f", "g", "h");
            assertText(values.get(3), Shape.of(1, 4), "α", "b", "c", "d");
            assertText(values.get(4), Shape.of(1, 4), "ε", "f", "g", "h");
        });
    }

    @Test void modernSplitPreservesComplexLanesWithRuntimeLengthsAndUnevenNumOutputs() throws Exception {
        float nan = Float.intBitsToFloat(0x7fc00123);
        var input = complex64(Shape.of(5), nan, -0.0f, 1, -1, 2, -2, 3, -3, 4, -4);
        List<Value> args = List.of(input, HostValue.longs(Shape.of(3), 2, 0, 3));
        var graph = graph("split", List.of("x", "sizes"), args)
                .addNode(node("Split", List.of("head", "empty", "tail"), "x", "sizes"))
                .addNode(node("Split", List.of("a", "b", "c"), "x", "").addAttribute(OnnxExport.integer("num_outputs", 3)))
                .addOutput(complexPort("head", ComplexPrecision.COMPLEX64, 2))
                .addOutput(complexPort("empty", ComplexPrecision.COMPLEX64, 0))
                .addOutput(complexPort("tail", ComplexPrecision.COMPLEX64, 3))
                .addOutput(complexPort("a", ComplexPrecision.COMPLEX64, 2))
                .addOutput(complexPort("b", ComplexPrecision.COMPLEX64, 2))
                .addOutput(complexPort("c", ComplexPrecision.COMPLEX64, 1));
        check(roundTrip(graph, 18), args, values -> {
            assertComplex64(values.get(0), Shape.of(2), nan, -0.0f, 1, -1);
            assertComplex64(values.get(1), Shape.of(0));
            assertComplex64(values.get(2), Shape.of(3), 2, -2, 3, -3, 4, -4);
            assertComplex64(values.get(3), Shape.of(2), nan, -0.0f, 1, -1);
            assertComplex64(values.get(4), Shape.of(2), 2, -2, 3, -3);
            assertComplex64(values.get(5), Shape.of(1), 4, -4);
        });
    }

    @Test void nativeSplitAndPadRebindTheSecondPartWithoutGuessingAnExtent() throws Exception {
        var words = new Port("words", new ValueType.Text(Shape.of(2, 5)));
        var sizes = new Port("sizes", HostValue.longs(Shape.of(2), 0, 0).type());
        var widths = new Port("widths", sizes.type());
        var axis = new Port("axis", HostValue.ints(Shape.of(1), 0).type());
        var split = ValueUpdateOps.split(new Port("old", new ValueType.Text(Shape.of(1, 7))),
                new Port("old_sizes", sizes.type()), -1, List.of("before", "after"));
        var parts = ValueUpdateOps.rebind(split, List.of(words, sizes), List.of("first", "tail"));
        var pad = ValueUpdateOps.pad(parts.outputs().getLast(), widths, Optional.empty(), Optional.of(axis),
                PadMode.CONSTANT, "padded");
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(words, sizes, widths, axis), List.of(parts, pad),
                List.of(parts.outputs().getFirst(), pad.outputs().getFirst()));
        var nativeFile = directory.resolve("parts.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var artifact = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("parts.onnx");
        Onnx.write(exported, artifact);
        var models = List.of(artifact, Onnx.read(exported));
        String[] tokens = {"a", "", "c", "犬\0", "e", "e\u0301", "g", "h", "i", "j"};
        var data = strings(Shape.of(2, 5), tokens);
        for (int cut : new int[]{1, 3, 5}) {
            var before = new java.util.ArrayList<String>();
            var after = new java.util.ArrayList<String>();
            for (int row = 0; row < 2; row++) {
                for (int col = 0; col < 5; col++) (col < cut ? before : after).add(tokens[row * 5 + col]);
                after.add("");
            }
            check(models, List.of(data, HostValue.longs(Shape.of(2), cut, 5 - cut), HostValue.longs(Shape.of(2), 0, 1),
                    HostValue.ints(Shape.of(1), -1)), values -> {
                assertText(values.getFirst(), Shape.of(2, cut), before.toArray(String[]::new));
                assertText(values.getLast(), Shape.of(2, 6 - cut), after.toArray(String[]::new));
            });
        }
        OnnxConformance.checkNativeExport(exported, "native-host-split-and-pad");
    }

    @Test void padSupportsOmittedConstantWithAxesAndAllModesAfterCropping() throws Exception {
        List<Value> args = List.of(strings(Shape.of(2, 4), "a", "b", "c", "d", "e", "f", "g", "h"),
                HostValue.longs(Shape.of(2), -1, 2), HostValue.ints(Shape.of(1), -1), strings(Shape.scalar(), "☆\0"));
        var graph = graph("pad", List.of("x", "pads", "axes", "fill"), args);
        for (String mode : List.of("constant", "edge", "reflect", "wrap")) {
            graph.addNode(node("Pad", mode, "x", "pads", "", "axes").addAttribute(textAttribute("mode", mode)))
                    .addOutput(textPort(mode, 2, 5));
        }
        graph.addNode(node("Pad", "filled", "x", "pads", "fill", "axes")).addOutput(textPort("filled", 2, 5));
        check(roundTrip(graph, 19), args, values -> {
            var shape = Shape.of(2, 5);
            assertText(values.get(0), shape, "b", "c", "d", "", "", "f", "g", "h", "", "");
            assertText(values.get(1), shape, "b", "c", "d", "d", "d", "f", "g", "h", "h", "h");
            assertText(values.get(2), shape, "b", "c", "d", "c", "b", "f", "g", "h", "g", "f");
            assertText(values.get(3), shape, "b", "c", "d", "b", "c", "f", "g", "h", "f", "g");
            assertText(values.get(4), shape, "b", "c", "d", "☆\0", "☆\0", "f", "g", "h", "☆\0", "☆\0");
        });
    }

    @Test void padPreservesComplexConstantBitsWithoutAxesAndHandlesAnEmptySource() throws Exception {
        float nan = Float.intBitsToFloat(0x7fc00456);
        List<Value> args = List.of(complex64(Shape.of(0)), HostValue.longs(Shape.of(2), 2, 1),
                complex64(Shape.scalar(), nan, -0.0f));
        var graph = graph("pad_empty", List.of("x", "pads", "fill"), args)
                .addNode(node("Pad", "custom", "x", "pads", "fill"))
                .addNode(node("Pad", "default", "x", "pads"))
                .addOutput(complexPort("custom", ComplexPrecision.COMPLEX64, 3))
                .addOutput(complexPort("default", ComplexPrecision.COMPLEX64, 3));
        check(roundTrip(graph, 13), args, values -> {
            assertComplex64(values.get(0), Shape.of(3), nan, -0.0f, nan, -0.0f, nan, -0.0f);
            assertComplex64(values.get(1), Shape.of(3), 0, 0, 0, 0, 0, 0);
        });
    }

    @Test void legacyScatterUpdatesStringElementsAndExportsTheModernOperator() throws Exception {
        List<Value> args = List.of(strings(Shape.of(2, 3), "a", "b", "c", "d", "e", "f"),
                HostValue.ints(Shape.of(2, 2), -1, 0, 1, -1), strings(Shape.of(2, 2), "X", "Y", "Z", "W"));
        var graph = graph("scatter", List.of("x", "indices", "updates"), args)
                .addNode(node("Scatter", "y", "x", "indices", "updates").addAttribute(OnnxExport.integer("axis", -1)))
                .addOutput(textPort("y", 2, 3));
        check(roundTrip(graph, 9), args, values -> assertText(values.getFirst(), Shape.of(2, 3), "Y", "b", "X", "d", "Z", "W"));
        assertEquals("ScatterElements", ModelProto.parseFrom(Files.readAllBytes(directory.resolve("exported.onnx")))
                .getGraph().getNode(0).getOpType());
    }

    @Test void scatterNdReplacesStringSlicesAndRejectsDuplicateNormalizedTargets() throws Exception {
        var input = strings(Shape.of(2, 3), "a", "b", "c", "d", "e", "f");
        var updates = strings(Shape.of(2, 3), "D", "E", "F", "α", "β", "γ");
        List<Value> args = List.of(input, HostValue.longs(Shape.of(2, 1), -1, 0), updates);
        var graph = graph("scatter_slices", List.of("x", "indices", "updates"), args)
                .addNode(node("ScatterND", "y", "x", "indices", "updates")).addOutput(textPort("y", 2, 3));
        var models = roundTrip(graph, 11);
        check(models, args, values -> assertText(values.getFirst(), Shape.of(2, 3), "α", "β", "γ", "D", "E", "F"));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(models.getFirst()).compileInference()) {
            var duplicate = List.<Value>of(input, HostValue.longs(Shape.of(2, 1), -1, 1), updates);
            var exception = assertThrows(IllegalArgumentException.class, () -> session.runValues(duplicate));
            assertTrue(exception.getMessage().contains("duplicate targets"));
        }
    }

    @Test void tensorScatterUsesSymbolicLastAxisAndWrapsBeforeAddingSequenceOffsets() throws Exception {
        var cacheShape = Shape.ofDimensions(new StaticDimension(2), new StaticDimension(2), new DynamicDimension("C"));
        var updateShape = Shape.ofDimensions(new StaticDimension(2), new StaticDimension(2), new DynamicDimension("L"));
        var cacheType = OnnxValueTypes.readTensor(OnnxTensor.INT32.number, cacheShape);
        var updateType = OnnxValueTypes.readTensor(OnnxTensor.INT32.number, updateShape);
        var starts = HostValue.longs(Shape.of(2), Long.MAX_VALUE, -1);
        var graph = GraphProto.newBuilder().setName("tensor_scatter")
                .addInput(OnnxValueTypes.port("cache", cacheType))
                .addInput(OnnxValueTypes.port("updates", updateType))
                .addInput(OnnxValueTypes.port("starts", starts.type()))
                .addNode(node("TensorScatter", "wrapped", "cache", "updates", "starts")
                        .addAttribute(OnnxExport.integer("axis", -1)).addAttribute(textAttribute("mode", "circular")))
                .addNode(node("TensorScatter", "prefill", "cache", "updates")
                        .addAttribute(OnnxExport.integer("axis", -1)))
                .addOutput(OnnxValueTypes.port("wrapped", cacheType))
                .addOutput(OnnxValueTypes.port("prefill", cacheType));
        var cache = HostValue.ints(Shape.of(2, 2, 5), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19);
        var update = HostValue.ints(Shape.of(2, 2, 3), 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
        check(roundTrip(graph, 24), List.of(cache, update, starts), values -> {
            assertEquals(cache.type(), values.getFirst().type());
            assertArrayEquals(new int[]{0, 1, 20, 21, 22, 5, 6, 23, 24, 25, 27, 28, 12, 13, 26, 30, 31, 17, 18, 29},
                    ((HostValue) values.getFirst()).toIntArray());
            assertEquals(cache.type(), values.get(1).type());
            assertArrayEquals(new int[]{20, 21, 22, 3, 4, 23, 24, 25, 8, 9, 26, 27, 28, 13, 14, 29, 30, 31, 18, 19},
                    ((HostValue) values.get(1)).toIntArray());
        });
    }

    @Test void scatterSupportsComplexAdditionAndMultiplicationWithRepeatedIndices() throws Exception {
        List<Value> args = List.of(complex64(Shape.of(3), 1, 2, 3, 4, 5, 6), HostValue.ints(Shape.of(4), -3, 0, 2, -1),
                complex64(Shape.of(4), 2, -1, -1, 4, -3, 2, 6, -2),
                complex128(Shape.of(2, 2), 1, 2, 3, 4, 2, 1, 4, -1), HostValue.longs(Shape.of(2, 1), 1, -1),
                complex128(Shape.of(2, 2), 3, 2, 0, 1, 1, 1, 2, 0));
        var graph = graph("scatter_reductions", List.of("a", "ai", "au", "m", "mi", "mu"), args)
                .addNode(node("ScatterElements", "sum", "a", "ai", "au").addAttribute(textAttribute("reduction", "add")))
                .addNode(node("ScatterND", "product", "m", "mi", "mu").addAttribute(textAttribute("reduction", "mul")))
                .addOutput(complexPort("sum", ComplexPrecision.COMPLEX64, 3))
                .addOutput(complexPort("product", ComplexPrecision.COMPLEX128, 2, 2));
        check(roundTrip(graph, 16), args, values -> {
            assertComplex64(values.get(0), Shape.of(3), 2, 5, 3, 4, 8, 6);
            assertComplex128(values.get(1), Shape.of(2, 2), 1, 2, 3, 4, -3, 11, 2, 8);
        });
    }

    @Test void stringScatterConcatenatesRepeatedUpdatesAndOrdersUnicodeCodePoints() throws Exception {
        var shape = Shape.of(2, 2);
        var data = strings(shape, "😀", "z", "r", "t");
        var updates = strings(shape, "\uffff", "a", "Ω", "b");
        var elements = HostValue.ints(shape, 0, 0, -2, -2);
        var tuples = HostValue.longs(Shape.of(2, 1), 0, -2);
        var args = List.of(data, elements, tuples, updates);
        var graph = graph("text_reductions", List.of("data", "elements", "tuples", "updates"), args);
        for (var kind : List.of("ScatterElements", "ScatterND")) {
            var indices = kind.equals("ScatterND") ? "tuples" : "elements";
            for (var mode : List.of("add", "min", "max")) {
                var name = indices + "_" + mode;
                graph.addNode(node(kind, name, "data", indices, "updates").addAttribute(textAttribute("reduction", mode)))
                        .addOutput(textPort(name, 2, 2));
            }
        }
        check(roundTrip(graph, 18), args, values -> {
            for (int i = 0; i < 6; i += 3) {
                assertText(values.get(i), shape, "😀\uffffΩ", "zab", "r", "t");
                assertText(values.get(i + 1), shape, "Ω", "a", "r", "t");
                assertText(values.get(i + 2), shape, "😀", "z", "r", "t");
            }
        });
    }

    @Test void complexScatterExtremaPreserveSelectedPayloadsAndSignedZeroTies() throws Exception {
        var shape = Shape.of(4);
        var nan = Double.longBitsToDouble(0x7ff8000000000a12L);
        var otherNaN = Double.longBitsToDouble(0x7ff8000000000bc3L);
        var args = List.of(complex64(shape, 2, 1, 2, 3, 2, -0f, 3, 4), HostValue.ints(shape, 0, 1, 2, 3),
                complex64(shape, 2, -2, 1, 4, 2, 0, Float.NaN, 0),
                complex128(shape, 2, 1, 2, nan, 2, -0d, 3, 4), HostValue.longs(Shape.of(4, 1), 0, 1, 2, 3),
                complex128(shape, 2, -2, 1, 4, 2, 0, otherNaN, 0));
        var graph = graph("complex_extrema", List.of("a", "ai", "au", "b", "bi", "bu"), args);
        for (var mode : List.of("min", "max")) {
            graph.addNode(node("ScatterElements", "elements_" + mode, "a", "ai", "au")
                            .addAttribute(textAttribute("reduction", mode)))
                    .addNode(node("ScatterND", "nd_" + mode, "b", "bi", "bu").addAttribute(textAttribute("reduction", mode)))
                    .addOutput(complexPort("elements_" + mode, ComplexPrecision.COMPLEX64, 4))
                    .addOutput(complexPort("nd_" + mode, ComplexPrecision.COMPLEX128, 4));
        }
        check(roundTrip(graph, 18), args, values -> {
            assertComplex64(values.get(0), shape, 2, -2, 1, 4, 2, -0f, 3, 4);
            assertComplex128(values.get(1), shape, 2, -2, 2, nan, 2, -0d, otherNaN, 0);
            assertComplex64(values.get(2), shape, 2, 1, 2, 3, 2, -0f, 3, 4);
            assertComplex128(values.get(3), shape, 2, 1, 2, nan, 2, -0d, otherNaN, 0);
        });
    }

    @Test void scatterRejectsStringMultiplicationAndExtremaBeforeOpset18() {
        var text = new ValueType.Text(Shape.of(1));
        var complex = new ValueType.Complex(ComplexPrecision.COMPLEX128, Shape.of(1));
        var elements = HostValue.longs(Shape.of(1), 0).type();
        var tuples = HostValue.longs(Shape.of(1, 1), 0).type();
        var mul = node("ScatterElements", "out", "a", "i", "u").addAttribute(textAttribute("reduction", "mul")).build();
        var min = node("ScatterND", "out", "a", "i", "u").addAttribute(textAttribute("reduction", "min")).build();
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> OnnxNativeUpdates.read(mul, 18, List.of(text, elements, text), Map.of())).getMessage().contains("not defined for STRING"));
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> OnnxNativeUpdates.read(min, 16, List.of(complex, tuples, complex), Map.of())).getMessage().contains("requires opset 18"));
    }

    @Test void triluKeepsBatchedLowerAndComplexUpperTrianglesWithoutChangingRetainedBits() throws Exception {
        double nan = Double.longBitsToDouble(0x7ff80000000000a7L);
        List<Value> args = List.of(strings(Shape.of(2, 2, 3), "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"),
                HostValue.longs(Shape.scalar(), -1), complex128(Shape.of(2, 2), nan, -0.0, 1, 2, 3, 4, 5, 6));
        var graph = graph("trilu", List.of("x", "k", "z"), args)
                .addNode(node("Trilu", "lower", "x", "k").addAttribute(OnnxExport.integer("upper", 0)))
                .addNode(node("Trilu", "upper", "z", ""))
                .addOutput(textPort("lower", 2, 2, 3)).addOutput(complexPort("upper", ComplexPrecision.COMPLEX128, 2, 2));
        check(roundTrip(graph, 14), args, values -> {
            assertText(values.get(0), Shape.of(2, 2, 3), "", "", "", "d", "", "", "", "", "", "j", "", "");
            assertComplex128(values.get(1), Shape.of(2, 2), nan, -0.0, 1, 2, 0, 0, 5, 6);
        });
    }

    @Test void oneHotTakesItsDtypeAndExactOnOffValuesFromTheValuesTensor() throws Exception {
        float nan = Float.intBitsToFloat(0x7fc00789);
        List<Value> args = List.of(HostValue.floats(Shape.of(4), -1.7f, 1.9f, 9, -3), HostValue.ints(Shape.of(1), 3),
                strings(Shape.of(2), "off", "✓"), complex64(Shape.of(2), -0.0f, -0.0f, nan, -1));
        var graph = graph("one_hot", List.of("indices", "depth", "text", "complex"), args)
                .addNode(node("OneHot", "labels", "indices", "depth", "text").addAttribute(OnnxExport.integer("axis", -2)))
                .addNode(node("OneHot", "lanes", "indices", "depth", "complex"))
                .addOutput(textPort("labels", 3, 4)).addOutput(complexPort("lanes", ComplexPrecision.COMPLEX64, 4, 3));
        check(roundTrip(graph, 11), args, values -> {
            assertText(values.get(0), Shape.of(3, 4), "off", "off", "off", "✓", "off", "✓", "off", "off", "✓", "off", "off", "off");
            assertComplex64(values.get(1), Shape.of(4, 3),
                    -0.0f, -0.0f, -0.0f, -0.0f, nan, -1,
                    -0.0f, -0.0f, nan, -1, -0.0f, -0.0f,
                    -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f,
                    nan, -1, -0.0f, -0.0f, -0.0f, -0.0f);
        });
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var model = ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build();
        var source = directory.resolve("source.onnx");
        Files.write(source, model.toByteArray());
        var artifact = directory.resolve("model.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var snapshot = Artifacts.loadCurrent(artifact);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, snapshot, Onnx.WeightStorage.EMBEDDED);
        return List.of(snapshot, Onnx.read(exported));
    }

    private static void check(List<ModelArtifact> models, List<? extends Value> input, Consumer<List<Value>> inspect) {
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        inspect.accept(session.runValues(input));
                    }
                }
            }
        }
    }

    private static GraphProto.Builder graph(String name, List<String> names, List<? extends Value> input) {
        var graph = GraphProto.newBuilder().setName(name);
        for (int i = 0; i < names.size(); i++) graph.addInput(OnnxValueTypes.port(names.get(i), input.get(i).type()));
        return graph;
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) { return node(kind, List.of(output), inputs); }
    private static NodeProto.Builder node(String kind, List<String> outputs, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addAllOutput(outputs).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder textAttribute(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }

    private static ValueInfoProto textPort(String name, long... dims) {
        return OnnxValueTypes.port(name, new ValueType.Text(Shape.of(dims)));
    }

    private static ValueInfoProto complexPort(String name, ComplexPrecision precision, long... dims) {
        return OnnxValueTypes.port(name, new ValueType.Complex(precision, Shape.of(dims)));
    }

    private static StringTensorValue strings(Shape shape, String... strings) { return StringTensorValue.of(shape, List.of(strings)); }
    private static ComplexTensorValue complex64(Shape shape, float... lanes) {
        return ComplexTensorValue.of(ComplexPrecision.COMPLEX64, shape, HostValue.floats(Shape.of(lanes.length), lanes));
    }
    private static ComplexTensorValue complex128(Shape shape, double... lanes) {
        return ComplexTensorValue.of(ComplexPrecision.COMPLEX128, shape, HostValue.doubles(Shape.of(lanes.length), lanes));
    }

    private static void assertText(Value actual, Shape shape, String... expected) {
        var value = (StringTensorValue) actual;
        assertEquals(shape, value.shape());
        assertEquals(List.of(expected), value.strings());
    }

    private static void assertComplex64(Value actual, Shape shape, float... expected) {
        var value = (ComplexTensorValue) actual;
        assertEquals(new ValueType.Complex(ComplexPrecision.COMPLEX64, shape), value.type());
        var lanes = value.interleaved().toFloatArray();
        int[] bits = new int[lanes.length], expectedBits = new int[expected.length];
        for (int i = 0; i < lanes.length; i++) bits[i] = Float.floatToRawIntBits(lanes[i]);
        for (int i = 0; i < expected.length; i++) expectedBits[i] = Float.floatToRawIntBits(expected[i]);
        assertArrayEquals(expectedBits, bits);
    }

    private static void assertComplex128(Value actual, Shape shape, double... expected) {
        var value = (ComplexTensorValue) actual;
        assertEquals(new ValueType.Complex(ComplexPrecision.COMPLEX128, shape), value.type());
        var lanes = value.interleaved().toDoubleArray();
        long[] bits = new long[lanes.length], expectedBits = new long[expected.length];
        for (int i = 0; i < lanes.length; i++) bits[i] = Double.doubleToRawLongBits(lanes[i]);
        for (int i = 0; i < expected.length; i++) expectedBits[i] = Double.doubleToRawLongBits(expected[i]);
        assertArrayEquals(expectedBits, bits);
    }
}
