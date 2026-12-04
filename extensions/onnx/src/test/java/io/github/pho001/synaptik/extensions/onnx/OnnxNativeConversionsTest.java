package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.ValueCastOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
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
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeConversionsTest {
    private static final String ML = "ai.onnx.ml";
    @TempDir Path directory;

    @Test void findsAnUnannotatedStringTemporaryInANumericInterface() throws Exception {
        var graph = GraphProto.newBuilder().setName("inferredText")
                .addInput(OnnxValueTypes.port("source", dense(DataType.INT64, Shape.of(2))))
                .addNode(node("Cast", "text", "source").addAttribute(to(TensorProto.DataType.STRING)))
                .addNode(node("Cast", "out", "text").addAttribute(to(TensorProto.DataType.INT64)))
                .addOutput(OnnxValueTypes.port("out", dense(DataType.INT64, Shape.of(2))));
        long[] expected = {Long.MIN_VALUE, Long.MAX_VALUE};
        check(roundTrip(graph, 9), List.of(HostValue.longs(Shape.of(2), expected)),
                outputs -> assertArrayEquals(expected, ((HostValue) outputs.getFirst()).toLongArray()));
    }

    @Test void castsStringsAndExactUnsignedValuesWithoutUsingTheTemplateShape() throws Exception {
        Shape shape = Shape.of(3);
        var unsigned = new ValueType.Tensor(new TensorDescriptor(EncodedDataType.UINT64, shape));
        var graph = GraphProto.newBuilder().setName("casts")
                .addInput(OnnxValueTypes.port("source", new ValueType.Text(shape)))
                .addInput(OnnxValueTypes.port("template", dense(DataType.FLOAT32, Shape.of(2, 1))))
                .addNode(node("Cast", "unsigned", "source").addAttribute(to(TensorProto.DataType.UINT64)))
                .addNode(node("Cast", "string", "unsigned").addAttribute(to(TensorProto.DataType.STRING)))
                .addNode(node("CastLike", "floats", "string", "template"))
                .addOutput(OnnxValueTypes.port("unsigned", unsigned))
                .addOutput(OnnxValueTypes.port("string", new ValueType.Text(shape)))
                .addOutput(OnnxValueTypes.port("floats", dense(DataType.FLOAT32, shape)));
        var text = List.of("0", "9007199254740993", "18446744073709551615");
        check(roundTrip(graph, 15), List.of(StringTensorValue.of(shape, text), HostValue.floats(Shape.of(2, 1), 0, 0)), values -> {
            assertArrayEquals(new long[]{0, 9007199254740993L, -1}, ((HostValue) values.get(0)).toLongArray());
            assertEquals(text, ((StringTensorValue) values.get(1)).strings());
            assertEquals(shape, ((HostValue) values.get(2)).descriptor().shape());
            assertArrayEquals(new float[]{0f, 0x1.0p53f, 0x1.0p64f}, ((HostValue) values.get(2)).toFloatArray());
        });
    }

    @Test void nativeTextAndComplexConversionsKeepExactUnsignedWordsAndFp6Codes() throws Exception {
        var textType = new ValueType.Text(Shape.ofDimensions(new DynamicDimension("length")));
        var text = new Port("text", textType);
        var template = new Port("template", new ValueType.Text(Shape.of(1)));
        var small = new Port("small", new ValueType.Text(Shape.of(3)));
        var fp6 = new Port("six_template", new ValueType.Tensor(new TensorDescriptor(EncodedDataType.FLOAT6E2M3, Shape.of(2, 1))));
        var u64 = new ValueType.Tensor(new TensorDescriptor(EncodedDataType.UINT64, Shape.scalar()));
        var complexType = new ValueType.Complex(ComplexPrecision.COMPLEX64, Shape.scalar());
        var numeric = ValueCastOps.cast(text, u64, true, CastRounding.UP, "numeric");
        var words = ValueCastOps.castLike(numeric.outputs().getFirst(), template, true, CastRounding.UP, "words");
        var complex = ValueCastOps.bitCast(numeric.outputs().getFirst(), complexType, "complex");
        var round = ValueCastOps.bitCast(complex.outputs().getFirst(), u64, "bits");
        var low = ValueCastOps.castLike(small, fp6, true, CastRounding.UP, "six");
        var root = new Block(List.of(text, template, small, fp6), List.of(numeric, words, complex, round, low),
                List.of(words.outputs().getFirst(), complex.outputs().getFirst(), round.outputs().getFirst(), low.outputs().getFirst()));
        var state = new StateSchema(List.of());
        var saved = directory.resolve("native-conversions.synmodel");
        Artifacts.save(saved, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)), StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("native-conversions.onnx");
        Onnx.write(wire, cold);
        var models = List.of(cold, Onnx.read(wire));
        var sentinel = StringTensorValue.of(Shape.of(1), List.of("unused"));
        var decimals = StringTensorValue.of(Shape.of(3), List.of("-0", "1.125", "-7.5"));
        var lowTemplate = HostValue.copyOf(((ValueType.Tensor) fp6.type()).descriptor(), java.lang.foreign.MemorySegment.ofArray(new int[]{0, 0}));
        for (long[] encoded : new long[][]{{0, 0x800000007fc00042L, -1L}, {}}) {
            var tokens = Arrays.stream(encoded).mapToObj(Long::toUnsignedString).toList();
            check(models, List.of(StringTensorValue.of(Shape.of(encoded.length), tokens), sentinel, decimals, lowTemplate), outputs -> {
                assertEquals(tokens, ((StringTensorValue) outputs.get(0)).strings());
                assertEquals(Shape.of(encoded.length), ((ComplexTensorValue) outputs.get(1)).shape());
                assertArrayEquals(encoded, ((HostValue) outputs.get(2)).toLongArray());
                assertArrayEquals(new int[]{32, 9, 63}, ((HostValue) outputs.get(3)).toIntArray());
            });
        }
        OnnxConformance.checkNativeExport(wire, "native-typed-conversions");
    }

    @Test void nativeHostConversionAcceptsPhysicalFloat8Lanes() {
        var words = new Port("words", new ValueType.Text(Shape.of(3)));
        var e4 = ValueCastOps.cast(words, dense(DataType.FLOAT8_E4M3, Shape.scalar()), true, CastRounding.UP, "e4");
        var e5 = ValueCastOps.cast(words, dense(DataType.FLOAT8_E5M2, Shape.scalar()), false, CastRounding.UP, "e5");
        var a = ValueCastOps.cast(e4.outputs().getFirst(), words.type(), true, CastRounding.UP, "a");
        var b = ValueCastOps.cast(e5.outputs().getFirst(), words.type(), true, CastRounding.UP, "b");
        var root = new Block(List.of(words), List.of(e4, e5, a, b),
                List.of(e4.outputs().getFirst(), e5.outputs().getFirst(), a.outputs().getFirst(), b.outputs().getFirst()));
        var state = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, state)), StateSnapshot.of(state, Map.of()));
        check(List.of(model), List.of(StringTensorValue.of(Shape.of(3), List.of("-0", "1", "-INF"))), outputs -> {
            assertArrayEquals(new byte[]{(byte) 0x80, 0x38, (byte) 0xfe}, ((HostValue) outputs.get(0)).toByteArray());
            assertArrayEquals(new byte[]{(byte) 0x80, 0x3c, (byte) 0xfc}, ((HostValue) outputs.get(1)).toByteArray());
            assertEquals(List.of("-0.0", "1.0", "-448.0"), ((StringTensorValue) outputs.get(2)).strings());
            assertEquals(List.of("-0.0", "1.0", "-INF"), ((StringTensorValue) outputs.get(3)).strings());
        });
    }

    @Test void acceptsSpecialFloatLiteralsAndPreservesLowFloatCodes() throws Exception {
        Shape shape = Shape.of(5);
        var target = new ValueType.Tensor(new TensorDescriptor(EncodedDataType.FLOAT8E4M3FN, shape));
        var graph = GraphProto.newBuilder().setName("lowFloat")
                .addInput(OnnxValueTypes.port("source", new ValueType.Text(shape)))
                .addNode(node("Cast", "encoded", "source").addAttribute(to(TensorProto.DataType.FLOAT8E4M3FN)))
                .addNode(node("Cast", "decoded", "encoded").addAttribute(to(TensorProto.DataType.STRING)))
                .addNode(node("Cast", "special", "source").addAttribute(to(TensorProto.DataType.DOUBLE)))
                .addOutput(OnnxValueTypes.port("encoded", target))
                .addOutput(OnnxValueTypes.port("decoded", new ValueType.Text(shape)))
                .addOutput(OnnxValueTypes.port("special", dense(DataType.FLOAT64, shape)));
        check(roundTrip(graph, 19), List.of(StringTensorValue.of(shape, List.of("1.0625", "-0", "+iNF", "-inF", "nAn"))), values -> {
            assertArrayEquals(new int[]{0x38, 0x80, 0x7e, 0xfe, 0x7f}, ((HostValue) values.get(0)).toIntArray());
            assertEquals(List.of("1.0", "-0.0", "448.0", "-448.0", "NaN"), ((StringTensorValue) values.get(1)).strings());
            double[] parsed = ((HostValue) values.get(2)).toDoubleArray();
            assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(parsed[1]));
            assertEquals(Double.POSITIVE_INFINITY, parsed[2]);
            assertEquals(Double.NEGATIVE_INFINITY, parsed[3]);
            assertTrue(Double.isNaN(parsed[4]));
        });
    }

    @Test void bitcastsUnannotatedComplexTemporariesAndPreservesPayloads() throws Exception {
        Shape shape = Shape.of(1, 2);
        var complex = new ValueType.Complex(ComplexPrecision.COMPLEX64, shape);
        var same = new ValueType.Complex(ComplexPrecision.COMPLEX128, Shape.of());
        var graph = GraphProto.newBuilder().setName("bits")
                .addInput(OnnxValueTypes.port("source", dense(DataType.INT64, shape)))
                .addInput(OnnxValueTypes.port("same", same))
                .addNode(node("BitCast", "complex", "source").addAttribute(to(TensorProto.DataType.COMPLEX64)))
                .addNode(node("BitCast", "real", "complex").addAttribute(to(TensorProto.DataType.DOUBLE)))
                .addNode(node("BitCast", "sameOut", "same").addAttribute(to(TensorProto.DataType.COMPLEX128)))
                .addOutput(OnnxValueTypes.port("real", dense(DataType.FLOAT64, shape)))
                .addOutput(OnnxValueTypes.port("sameOut", same));
        var narrowGraph = GraphProto.newBuilder().setName("invalidBits")
                .addInput(OnnxValueTypes.port("source", complex))
                .addNode(node("BitCast", "out", "source").addAttribute(to(TensorProto.DataType.FLOAT)))
                .addOutput(OnnxValueTypes.port("out", dense(DataType.FLOAT32, shape)));
        var invalid = assertThrows(IOException.class, () -> Onnx.read(source(narrowGraph, 26)));
        assertTrue(invalid.getMessage().contains("equal input and output bit widths"));
        long[] bits = {0x800000007fc00042L, 0x7ff80000ffc01234L};
        long[] wideBits = {0x7ff8000000000042L, Long.MIN_VALUE};
        var lanes = ByteBuffer.allocate(16).order(ByteOrder.nativeOrder()).putLong(wideBits[0]).putLong(wideBits[1]);
        var complexInput = ComplexTensorValue.of(ComplexPrecision.COMPLEX128, Shape.of(),
                HostValue.copyOf(new TensorDescriptor(DataType.FLOAT64, Shape.of(2)), lanes.array()));
        check(roundTrip(graph, 26), List.of(HostValue.longs(shape, bits), complexInput), outputs -> {
            var actual = (HostValue) outputs.get(0);
            assertEquals(shape, actual.descriptor().shape());
            double[] converted = actual.toDoubleArray();
            assertEquals(bits[0], Double.doubleToRawLongBits(converted[0]));
            assertEquals(bits[1], Double.doubleToRawLongBits(converted[1]));
            assertArrayEquals(lanes.array(), ((ComplexTensorValue) outputs.get(1)).interleaved().toByteArray());
        });
    }

    @Test void extractsTextFeaturesThenBuildsWeightedSkipNgramVectors() throws Exception {
        var graph = GraphProto.newBuilder().setName("textFeatures")
                .addInput(OnnxValueTypes.port("tokens", new ValueType.Text(Shape.of(4))))
                .addInput(OnnxValueTypes.port("indices", dense(DataType.INT64, Shape.of(2, 2))))
                .addNode(node("ArrayFeatureExtractor", "selected", "tokens", "indices").setDomain(ML))
                .addNode(node("TfIdfVectorizer", "vector", "selected")
                        .addAttribute(OnnxExport.integer("min_gram_length", 1))
                        .addAttribute(OnnxExport.integer("max_gram_length", 2))
                        .addAttribute(OnnxExport.integer("max_skip_count", 1))
                        .addAttribute(attribute("mode", AttributeType.STRING).setS(ByteString.copyFromUtf8("TFIDF")))
                        .addAttribute(attribute("ngram_counts", AttributeType.INTS).addAllInts(List.of(0L, 1L)))
                        .addAttribute(attribute("ngram_indexes", AttributeType.INTS).addAllInts(List.of(0L, 1L)))
                        .addAttribute(attribute("weights", AttributeType.FLOATS).addAllFloats(List.of(2f, 3f)))
                        .addAttribute(attribute("pool_strings", AttributeType.STRINGS).addAllStrings(
                                List.of(ByteString.copyFromUtf8("猫"), ByteString.copyFromUtf8("犬"), ByteString.copyFromUtf8("猫")))))
                .addOutput(OnnxValueTypes.port("vector", dense(DataType.FLOAT32, Shape.of(1, 2))));
        check(roundTrip(graph, 9), List.of(StringTensorValue.of(Shape.of(4), List.of("猫", "·", "犬", "unused")),
                HostValue.longs(Shape.of(2, 2), 2, 1, 0, 0)), outputs -> {
            var output = (HostValue) outputs.getFirst();
            assertEquals(Shape.of(1, 2), output.descriptor().shape());
            assertArrayEquals(new float[]{4, 3}, output.toFloatArray());
        });
    }

    @Test void vectorizesExactIntegerTokensWithWeightedSharedSlots() throws Exception {
        var shape = Shape.of(2, 5);
        for (var dtype : List.of(DataType.INT32, DataType.INT64)) {
            long a = dtype == DataType.INT32 ? Integer.MAX_VALUE - 1L : 1L << 53;
            long b = a + 1;
            long filler = dtype == DataType.INT32 ? Integer.MIN_VALUE : Long.MIN_VALUE;
            var pool = List.of(a, a, b, b, a, a, b, a);
            var graph = GraphProto.newBuilder().setName("numericTfIdf" + dtype)
                    .addInput(OnnxValueTypes.port("x", dense(dtype, shape)))
                    .addNode(node("TfIdfVectorizer", "y", "x")
                            .addAttribute(OnnxExport.integer("min_gram_length", 2))
                            .addAttribute(OnnxExport.integer("max_gram_length", 2))
                            .addAttribute(OnnxExport.integer("max_skip_count", 1))
                            .addAttribute(attribute("mode", AttributeType.STRING).setS(ByteString.copyFromUtf8("TFIDF")))
                            .addAttribute(attribute("ngram_counts", AttributeType.INTS).addAllInts(List.of(0L, 1L, 5L)))
                            .addAttribute(attribute("ngram_indexes", AttributeType.INTS).addAllInts(List.of(2L, 0L, 0L, 1L)))
                            .addAttribute(attribute("weights", AttributeType.FLOATS).addAllFloats(List.of(100f, 2f, 3f, 100f)))
                            .addAttribute(attribute("pool_int64s", AttributeType.INTS).addAllInts(pool)))
                    .addOutput(OnnxValueTypes.port("y", dense(DataType.FLOAT32, Shape.of(2, 3))));
            var models = roundTrip(graph, 9);
            var exported = ModelProto.parseFrom(Files.readAllBytes(directory.resolve("exported.onnx"))).getGraph().getNode(0);
            assertEquals("TfIdfVectorizer", exported.getOpType());
            assertEquals("", exported.getDomain());
            assertEquals(pool, exported.getAttributeList().stream().filter(attr -> attr.getName().equals("pool_int64s"))
                    .findFirst().orElseThrow().getIntsList());
            var input = dtype == DataType.INT32
                    ? HostValue.ints(shape, (int) a, (int) filler, (int) b, (int) a, (int) a,
                            (int) b, (int) b, (int) filler, (int) b, (int) b)
                    : HostValue.longs(shape, a, filler, b, a, a, b, b, filler, b, b);
            check(models, List.of(input), outputs -> {
                var output = (HostValue) outputs.getFirst();
                assertEquals(Shape.of(2, 3), output.descriptor().shape());
                assertArrayEquals(new float[]{8, 0, 0, 0, 0, 0}, output.toFloatArray());
            });
        }
    }

    private Path source(GraphProto.Builder graph, int opset) throws Exception {
        var source = directory.resolve(graph.getName() + ".onnx");
        var model = ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(ML).setVersion(4));
        return Files.write(source, model.build().toByteArray());
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var nativeFile = directory.resolve("model.synmodel");
        Artifacts.save(nativeFile, Onnx.read(source(graph, opset)));
        var artifact = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, artifact, Onnx.WeightStorage.EMBEDDED);
        return List.of(artifact, Onnx.read(exported));
    }

    private static void check(List<ModelArtifact> models, List<? extends Value> input, Consumer<List<Value>> inspect) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        inspect.accept(session.runValues(input));
                    }
                }
            }
        }
    }

    private static ValueType.Tensor dense(DataType dtype, Shape shape) {
        return new ValueType.Tensor(new TensorDescriptor(dtype, shape));
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder to(TensorProto.DataType type) {
        return OnnxExport.integer("to", type.getNumber());
    }

    private static AttributeProto.Builder attribute(String name, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }
}
