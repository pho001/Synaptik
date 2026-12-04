package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.TextOps;
import io.github.pho001.synaptik.artifact.ValueLayoutOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.MapValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.execution.SparseTensorValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.ml.FittedValues;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxNativeValueTest {
    private static final String ML = "ai.onnx.ml";
    private static final Shape SCALAR = Shape.of();
    @TempDir Path directory;

    @Test void mapsPreserveExactSignedLabelsAndMissingVocabularyEntries() throws Exception {
        long high = (1L << 55) + 1;
        var map = new ValueType.Associative(ValueType.KeyType.INT64, dense(DataType.FLOAT32));
        var graph = GraphProto.newBuilder().setName("maps")
                .addInput(OnnxValueTypes.port("x", dense(DataType.FLOAT32, 1, 2)))
                .addInput(OnnxValueTypes.port("features", map))
                .addNode(node("Neg", "scores", "x"))
                .addNode(node("ZipMap", "classes", "scores").setDomain(ML)
                        .addAttribute(attribute("classlabels_int64s", AttributeType.INTS).addInts(high).addInts(-10)))
                .addNode(node("DictVectorizer", "vector", "features").setDomain(ML)
                        .addAttribute(attribute("int64_vocabulary", AttributeType.INTS).addInts(-10).addInts(high).addInts(4)))
                .addOutput(OnnxValueTypes.port("classes", new ValueType.Sequence(map)))
                .addOutput(OnnxValueTypes.port("vector", dense(DataType.FLOAT32, 3)));
        var values = MapValue.of(map, Map.of(high, HostValue.floats(SCALAR, 9)));
        check(roundTrip(graph, false), List.of(HostValue.floats(Shape.of(1, 2), 1, -4), values), result -> {
            var classes = (MapValue) ((SequenceValue) result.getFirst()).elements().getFirst();
            assertEquals(List.of(high, -10L), List.copyOf(classes.entries().keySet()));
            assertArrayEquals(new float[] {-1}, ((HostValue) classes.entries().get(high)).toFloatArray());
            assertArrayEquals(new float[] {4}, ((HostValue) classes.entries().get(-10L)).toFloatArray());
            assertArrayEquals(new float[] {0, 9, 0}, ((HostValue) result.get(1)).toFloatArray());
        });
    }

    @Test void castsMapsInKeyOrderAndNormalizesUnicodeBeforeCategoryLookup() throws Exception {
        var text = new ValueType.Text(SCALAR);
        var type = new ValueType.Associative(ValueType.KeyType.INT64, text);
        var graph = GraphProto.newBuilder().setName("categorical")
                .addInput(OnnxValueTypes.port("terms", type))
                .addNode(node("CastMap", "ordered", "terms").setDomain(ML).addAttribute(text("cast_to", "TO_STRING")))
                .addNode(node("StringNormalizer", "words", "ordered").addAttribute(text("case_change_action", "LOWER"))
                        .addAttribute(attribute("stopwords", AttributeType.STRINGS).addStrings(ByteString.copyFromUtf8("the"))))
                .addNode(node("CategoryMapper", "ids", "words").setDomain(ML)
                        .addAttribute(attribute("cats_strings", AttributeType.STRINGS).addStrings(ByteString.copyFromUtf8("kočka"))
                                .addStrings(ByteString.copyFromUtf8("pes")))
                        .addAttribute(attribute("cats_int64s", AttributeType.INTS).addInts(81).addInts(19)))
                .addOutput(OnnxValueTypes.port("words", new ValueType.Text(Shape.of(2))))
                .addOutput(OnnxValueTypes.port("ids", dense(DataType.INT64, 2)));
        var input = MapValue.of(type, Map.of(3L, StringTensorValue.of(SCALAR, List.of("KOČKA")),
                -8L, StringTensorValue.of(SCALAR, List.of("PES")), 2L, StringTensorValue.of(SCALAR, List.of("The"))));
        check(roundTrip(graph, false), List.of(input), result -> {
            assertEquals(List.of("pes", "kočka"), ((StringTensorValue) result.getFirst()).strings());
            assertArrayEquals(new long[] {19, 81}, ((HostValue) result.get(1)).toLongArray());
        });
    }

    @Test void externalSparseConstantsKeepLargeFlatIndicesAndExplicitZeroEntries() throws Exception {
        long row = 3_000_000_000L;
        var type = new ValueType.Sparse(new TensorDescriptor(DataType.FLOAT32, Shape.of(row + 1, 2)));
        var values = TensorProto.newBuilder().setName("data").setDataType(OnnxTensor.FLOAT32.number)
                .addDims(2).addFloatData(-4).addFloatData(-0.0f);
        var coordinate = TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number).addDims(2).addDims(2)
                .addInt64Data(0).addInt64Data(1).addInt64Data(row).addInt64Data(1);
        var literal = SparseTensorProto.newBuilder().setValues(values).setIndices(coordinate).addDims(row + 1).addDims(2);
        var graph = GraphProto.newBuilder().setName("sparse")
                .addSparseInitializer(literal).addOutput(OnnxValueTypes.port("data", type));
        check(roundTrip(graph, true), List.of(), result -> {
            var sparse = (SparseTensorValue) result.getFirst();
            assertEquals(type, sparse.type());
            assertArrayEquals(new long[] {1, 2 * row + 1}, sparse.indices().toLongArray());
            assertEquals(Integer.MIN_VALUE, Float.floatToRawIntBits(sparse.values().toFloatArray()[1]));
            assertThrows(IllegalArgumentException.class, sparse::dense);
        });
    }

    @Test void admitsSparsePublicInputsWithoutExpandingThem() throws Exception {
        var descriptor = new TensorDescriptor(DataType.INT64, Shape.of(2, 3));
        var type = new ValueType.Sparse(descriptor);
        var port = OnnxValueTypes.port("input", type);
        var graph = GraphProto.newBuilder().setName("sparse_identity").addInput(port).addOutput(port);
        var sparse = SparseTensorValue.of(descriptor, HostValue.longs(Shape.of(2), 1, 5), HostValue.longs(Shape.of(2), -7, 9));
        check(roundTrip(graph, false), List.of(sparse), result -> {
            var output = (SparseTensorValue) result.getFirst();
            assertArrayEquals(new long[] {1, 5}, output.indices().toLongArray());
            assertArrayEquals(new long[] {0, -7, 0, 0, 0, 9}, output.dense().toLongArray());
        });
    }

    @Test void sparseStringPortsPreserveExplicitEmptyStringsAndUnicode() throws Exception {
        var type = new ValueType.SparseSpecial(new ValueType.Text(Shape.of(2, 3)));
        var values = TensorProto.newBuilder().setName("data").setDataType(OnnxValueTypes.STRING).addDims(2)
                .addStringData(ByteString.copyFromUtf8("ž\0猫")).addStringData(ByteString.EMPTY);
        var positions = TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number).addDims(2).addDims(2)
                .addAllInt64Data(List.of(0L, 2L, 1L, 2L));
        var literal = SparseTensorProto.newBuilder().setValues(values).setIndices(positions).addAllDims(List.of(2L, 3L));
        var port = OnnxValueTypes.port("data", type);
        var input = OnnxValueTypes.port("public", type);
        var graph = GraphProto.newBuilder().setName("sparse_strings").addSparseInitializer(literal)
                .addInput(input).addOutput(port).addOutput(input);
        var external = SparseTensorValue.of(type, HostValue.longs(Shape.of(1), 4),
                StringTensorValue.of(Shape.of(1), List.of("🙂")));
        check(roundTrip(graph, true), List.of(external), result -> {
            var sparse = (SparseTensorValue) result.getFirst();
            assertEquals(type, sparse.type());
            assertArrayEquals(new long[] {2, 5}, sparse.indices().toLongArray());
            assertEquals(List.of("ž\0猫", ""), ((StringTensorValue) sparse.storedValues()).strings());
            assertEquals(List.of("", "", "ž\0猫", "", "", ""), ((StringTensorValue) sparse.toDenseValue()).strings());
            assertEquals(List.of("🙂"), ((StringTensorValue) ((SparseTensorValue) result.get(1)).storedValues()).strings());
        });
        assertThrows(IllegalArgumentException.class, () -> SparseTensorValue.of(type, HostValue.longs(Shape.of(2), 2, 2),
                StringTensorValue.of(Shape.of(2), List.of("x", "y"))));
    }

    @Test void sparseComplexExternalConstantsPreserveLanesAndImplicitZeros() throws Exception {
        var type = new ValueType.SparseSpecial(new ValueType.Complex(ValueType.ComplexPrecision.COMPLEX128, Shape.of(3)));
        long nan = 0x7ff8000000000123L;
        var bytes = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putLong(Long.MIN_VALUE).putLong(nan);
        var values = TensorProto.newBuilder().setName("data").setDataType(OnnxValueTypes.COMPLEX128).addDims(1)
                .setRawData(ByteString.copyFrom(bytes.array()));
        var indices = TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number).addDims(1).addInt64Data(1);
        var graph = GraphProto.newBuilder().setName("sparse_complex")
                .addSparseInitializer(SparseTensorProto.newBuilder().setValues(values).setIndices(indices).addDims(3))
                .addOutput(OnnxValueTypes.port("data", type));
        check(roundTrip(graph, true), List.of(), result -> {
            var sparse = (SparseTensorValue) result.getFirst();
            assertEquals(type, sparse.type());
            assertArrayEquals(new long[] {1}, sparse.indices().toLongArray());
            var data = ((ComplexTensorValue) sparse.toDenseValue()).interleaved().toDoubleArray();
            var bits = new long[data.length];
            for (int i = 0; i < bits.length; i++) bits[i] = Double.doubleToRawLongBits(data[i]);
            assertArrayEquals(new long[] {0, 0, Long.MIN_VALUE, nan, 0, 0}, bits);
        });
    }

    @Test void complexConstantsRetainNaNPayloadsAndSignedZerosWhenTransposed() throws Exception {
        var bits = new long[] {0x7ff80000000000a7L, Long.MIN_VALUE, 0, 0x3ff0000000000000L,
                0x4000000000000000L, Long.MIN_VALUE, 0xc008000000000000L, 0};
        var bytes = ByteBuffer.allocate(bits.length * Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (long bit : bits) bytes.putLong(bit);
        var tensor = TensorProto.newBuilder().setDataType(OnnxValueTypes.COMPLEX128).addDims(2).addDims(2)
                .setRawData(ByteString.copyFrom(bytes.array()));
        var type = new ValueType.Complex(ValueType.ComplexPrecision.COMPLEX128, Shape.of(2, 2));
        var graph = GraphProto.newBuilder().setName("complex")
                .addNode(node("Constant", "z").addAttribute(attribute("value", AttributeType.TENSOR).setT(tensor)))
                .addNode(node("Transpose", "out", "z")).addOutput(OnnxValueTypes.port("out", type));
        check(roundTrip(graph, true), List.of(), result -> {
            var value = (ComplexTensorValue) result.getFirst();
            assertEquals(type, value.type());
            var actual = value.interleaved().toDoubleArray();
            long[] actualBits = new long[actual.length];
            for (int i = 0; i < actualBits.length; i++) actualBits[i] = Double.doubleToRawLongBits(actual[i]);
            assertArrayEquals(new long[] {bits[0], bits[1], bits[4], bits[5], bits[2], bits[3], bits[6], bits[7]}, actualBits);
        });
    }

    @Test void unicodeStringsKeepEmbeddedNulAndUseRe2Properties() throws Exception {
        var type = new ValueType.Text(Shape.of(2));
        var graph = GraphProto.newBuilder().setName("text")
                .addInput(OnnxValueTypes.port("head", type))
                .addNode(node("Constant", "suffix").addAttribute(text("value_string", "\0ž")))
                .addNode(node("StringConcat", "joined", "head", "suffix"))
                .addNode(node("RegexFullMatch", "greek", "joined").addAttribute(text("pattern", "\\p{Greek}.*")))
                .addOutput(OnnxValueTypes.port("joined", type))
                .addOutput(OnnxValueTypes.port("greek", dense(DataType.BOOL, 2)));
        check(roundTrip(graph, false), List.of(StringTensorValue.of(Shape.of(2), List.of("α", "🙂"))), result -> {
            assertEquals(List.of("α\0ž", "🙂\0ž"), ((StringTensorValue) result.getFirst()).strings());
            assertArrayEquals(new byte[] {1, 0}, ((HostValue) result.get(1)).toByteArray());
        });
    }

    @Test void nativeTextTensorsBroadcastSplitAndFilterWithoutWireAuthoring() throws Exception {
        var left = new Port("left", new ValueType.Text(Shape.of(2, 1)));
        var right = new Port("right", new ValueType.Text(Shape.of(1, 2)));
        var joined = TextOps.concat(left, right, "joined");
        var words = joined.outputs().getFirst();
        var split = TextOps.split(words, "|", 1, "tokens", "counts");
        var equal = TextOps.equal(words, left, "equal");
        var regex = TextOps.regexFullMatch(words, "red\\|.*", "matches");
        var normal = TextOps.normalize(right, TextOps.CaseChange.UPPER, false, "C", List.of("BLUE"), "filtered");
        var outputs = List.of(words, split.outputs().get(0), split.outputs().get(1), equal.outputs().getFirst(),
                regex.outputs().getFirst(), normal.outputs().getFirst());
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(left, right), List.of(joined, split, equal, regex, normal), outputs);
        var program = ModelProgram.structured(new StructuredGraph(root, schema)).withPortNames(
                List.of(left.name(), right.name()), outputs.stream().map(Port::name).toList());
        var saved = directory.resolve("strings.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var restored = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("strings.onnx");
        Onnx.write(wire, restored);
        check(List.of(restored, Onnx.read(wire)), List.of(StringTensorValue.of(Shape.of(2, 1), List.of("red|", "")),
                StringTensorValue.of(Shape.of(1, 2), List.of("blue", ""))), result -> {
            assertEquals(List.of("red|blue", "red|", "blue", ""), ((StringTensorValue) result.getFirst()).strings());
            assertEquals(Shape.of(2, 2, 2), ((StringTensorValue) result.get(1)).shape());
            assertEquals(List.of("red", "blue", "red", "", "blue", "", "", ""), ((StringTensorValue) result.get(1)).strings());
            assertArrayEquals(new long[]{2, 2, 1, 1}, ((HostValue) result.get(2)).toLongArray());
            assertArrayEquals(new byte[]{0, 1, 0, 1}, ((HostValue) result.get(3)).toByteArray());
            assertArrayEquals(new byte[]{1, 1, 0, 0}, ((HostValue) result.get(4)).toByteArray());
            assertEquals(Shape.of(1, 1), ((StringTensorValue) result.get(5)).shape());
            assertEquals(List.of(""), ((StringTensorValue) result.get(5)).strings());
        });
        OnnxConformance.checkNativeExport(wire, "native-text-composition");
    }

    @Test void nativeReboundZipMapsExportBothKeyTypesWithoutReencodingScores() throws Exception {
        var batch = Shape.ofDimensions(OnnxValueTypes.unknown(), Shape.of(2).dimension(0));
        var scores = new Port("scores", new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, batch)));
        long high = (1L << 55) + 1;
        var words = List.of("雪\0", "β");
        var ids = List.of(high, -17L);
        var text = FittedValues.zipMap("row", "text_row", dense(DataType.FLOAT32, 2), new FittedValues.TextKeys(words));
        var codes = FittedValues.zipMap("row", "code_row", dense(DataType.FLOAT32, 2), new FittedValues.IntegerKeys(ids));
        var textMap = FittedValues.rebindZipMap(text, scores, "text_maps");
        var codeMap = FittedValues.rebindZipMap(codes, scores, "integer_maps");
        var outputs = List.of(textMap.outputs().getFirst(), codeMap.outputs().getFirst());
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(scores), List.of(textMap, codeMap), outputs);
        var program = ModelProgram.structured(new StructuredGraph(root, schema)).withPortNames(
                List.of(scores.name()), outputs.stream().map(Port::name).toList());
        var saved = directory.resolve("fitted-zipmap.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var restored = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("fitted-zipmap.onnx");
        Onnx.write(wire, restored);
        var models = List.of(restored, Onnx.read(wire));
        int[] lanes = {0x8000_0000, 0x7fca_0123, 0x40e0_0000, 0xff80_0000};
        for (var provider : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        var result = session.runValues(List.of(HostValue.floats(Shape.of(2, 2),
                                Float.intBitsToFloat(lanes[0]), Float.intBitsToFloat(lanes[1]),
                                Float.intBitsToFloat(lanes[2]), Float.intBitsToFloat(lanes[3]))));
                        for (int output = 0; output < 2; output++) {
                            var keys = output == 0 ? words : ids;
                            var rows = ((SequenceValue) result.get(output)).elements();
                            assertEquals(2, rows.size(), provider);
                            for (int row = 0; row < 2; row++) {
                                var entries = ((MapValue) rows.get(row)).entries();
                                assertEquals(Set.copyOf(keys), entries.keySet(), provider);
                                for (int column = 0; column < 2; column++) {
                                    var value = (HostValue) entries.get(keys.get(column));
                                    assertEquals(lanes[row * 2 + column], Float.floatToRawIntBits(value.toFloatArray()[0]), provider);
                                }
                            }
                        }
                        var empty = session.runValues(List.of(HostValue.floats(Shape.of(0, 2))));
                        for (var output : empty) assertEquals(List.of(), ((SequenceValue) output).elements(), provider);
                    }
                }
            }
        OnnxConformance.checkNativeExport(wire, "native-rebound-zipmap");
    }

    @Test void loopStacksStringEmissionsAndCanReturnAnEmptyTypedScan() throws Exception {
        var text = new ValueType.Text(Shape.of(2));
        var output = new ValueType.Text(Shape.ofDimensions(OnnxValueTypes.unknown(), Shape.of(2).dimension(0)));
        var bool = dense(DataType.BOOL);
        var body = GraphProto.newBuilder().setName("body")
                .addInput(OnnxValueTypes.port("i", dense(DataType.INT64))).addInput(OnnxValueTypes.port("cond", bool))
                .addNode(node("Identity", "next_cond", "cond"))
                .addNode(node("Identity", "emit", "x"))
                .addOutput(OnnxValueTypes.port("next_cond", bool)).addOutput(OnnxValueTypes.port("emit", text));
        var graph = GraphProto.newBuilder().setName("loop_text").addInput(OnnxValueTypes.port("n", dense(DataType.INT64)))
                .addInput(OnnxValueTypes.port("x", text))
                .addNode(node("Loop", "out", "n", "").addAttribute(attribute("body", AttributeType.GRAPH).setG(body)))
                .addOutput(OnnxValueTypes.port("out", output));
        var models = roundTrip(graph, false);
        var input = StringTensorValue.of(text.shape(), List.of("ž", ""));
        check(models, List.of(HostValue.longs(SCALAR, 2), input), result -> {
            var scan = (StringTensorValue) result.getFirst();
            assertEquals(Shape.of(2, 2), scan.shape());
            assertEquals(List.of("ž", "", "ž", ""), scan.strings());
        });
        check(models, List.of(HostValue.longs(SCALAR, 0), input), result -> {
            var scan = (StringTensorValue) result.getFirst();
            assertEquals(Shape.of(0, 2), scan.shape());
            assertEquals(List.of(), scan.strings());
        });
    }

    @Test void centeredCropAndCircularBatchedUpdatePreserveStrings() throws Exception {
        var source = new ValueType.Text(Shape.of(2, 2, 3));
        var updated = new ValueType.Text(Shape.of(2, 2, 5));
        var graph = GraphProto.newBuilder().setName("center_crop_scatter")
                .addInput(OnnxValueTypes.port("x", source)).addInput(OnnxValueTypes.port("u", source))
                .addInput(OnnxValueTypes.port("target", dense(DataType.INT32, 1)))
                .addInput(OnnxValueTypes.port("starts", dense(DataType.INT64, 2)))
                .addNode(node("CenterCropPad", "padded", "x", "target").addAttribute(attribute("axes", AttributeType.INTS).addInts(-1)))
                .addNode(node("TensorScatter", "out", "padded", "u", "starts").addAttribute(text("mode", "circular"))
                        .addAttribute(attribute("axis", AttributeType.INT).setI(-1)))
                .addOutput(OnnxValueTypes.port("out", updated));
        var x = StringTensorValue.of(source.shape(), List.of("a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"));
        var update = StringTensorValue.of(source.shape(), List.of("x", "y", "z", "1", "2", "3", "q", "r", "s", "4", "5", "6"));
        check(roundTrip(graph, false, 24), List.of(x, update, HostValue.ints(Shape.of(1), 5), HostValue.longs(Shape.of(2), 4, 2)),
                result -> assertEquals(List.of("y", "z", "b", "c", "x", "2", "3", "e", "f", "1",
                        "", "g", "q", "r", "s", "", "j", "4", "5", "6"), ((StringTensorValue) result.getFirst()).strings()));
    }

    @Test void nativeLayoutsRebindAgainstTheRuntimeRankOfTextValues() throws Exception {
        var words = new Port("words", new ValueType.Text(Shape.of(2, 3)));
        var target = new Port("target", new ValueType.Tensor(new TensorDescriptor(DataType.INT64,
                Shape.ofDimensions(new DynamicDimension("rank")))));
        var axes = new Port("axes", new ValueType.Tensor(new TensorDescriptor(DataType.INT64,
                Shape.ofDimensions(new DynamicDimension("num_axes")))));
        var reshape = ValueLayoutOps.reshape(words, target, true, "reshaped");
        var transpose = ValueLayoutOps.rebind(ValueLayoutOps.transpose(words, Optional.empty(), "old"),
                reshape.outputs(), "transposed");
        var lift = ValueLayoutOps.unsqueeze(transpose.outputs().getFirst(), axes, "lifted");
        var restore = ValueLayoutOps.squeeze(lift.outputs().getFirst(), axes, "restored");
        var flatten = ValueLayoutOps.flatten(restore.outputs().getFirst(), -1, "matrix");
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(words, target, axes), List.of(reshape, transpose, lift, restore, flatten), flatten.outputs());
        var nativePath = directory.resolve("layout.synmodel");
        Artifacts.save(nativePath, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var loaded = Artifacts.loadCurrent(nativePath);
        var exported = directory.resolve("layout.onnx");
        Onnx.write(exported, loaded);
        var models = List.of(loaded, Onnx.read(exported));
        var labels = StringTensorValue.of(Shape.of(2, 3), List.of("猫\0", "β", "c", "d", "e\u0301", "f"));
        check(models, List.of(labels, HostValue.longs(Shape.of(2), 3, 2), HostValue.longs(Shape.of(1), 0)), values -> {
            var output = (StringTensorValue) values.getFirst();
            assertEquals(Shape.of(2, 3), output.shape());
            assertEquals(List.of("猫\0", "c", "e\u0301", "β", "d", "f"), output.strings());
        });
        check(models, List.of(labels, HostValue.longs(Shape.of(3), 1, 2, 3), HostValue.longs(Shape.of(2), 0, -1)), values -> {
            var output = (StringTensorValue) values.getFirst();
            assertEquals(Shape.of(6, 1), output.shape());
            assertEquals(List.of("猫\0", "d", "β", "e\u0301", "c", "f"), output.strings());
        });
        OnnxConformance.checkNativeExport(exported, "native-host-value-layout");
    }

    @Test void authorsHostSelectionsAndLogicalSizeQueriesWithoutWireOperators() throws Exception {
        var words = new Port("words", textType(2, 3));
        var indices = new Port("indices", dense(DataType.INT64, 2));
        var condition = new Port("condition", dense(DataType.BOOL, 2, 1));
        var fallback = new Port("fallback", textType());
        var gathered = ValueLayoutOps.gather(words, indices, -1, "gathered");
        var row = gathered.outputs().getFirst();
        var doubled = ValueLayoutOps.concatenate(List.of(row, row), -1, "doubled");
        var choice = ValueLayoutOps.select(condition, doubled.outputs().getFirst(), fallback, "selected");
        var selected = choice.outputs().getFirst();
        var shape = ValueLayoutOps.shapeOf(selected, -1, Long.MAX_VALUE, "cols");
        var size = ValueLayoutOps.size(selected, "size");
        var locations = ValueLayoutOps.nonZero(selected, "locations");
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(words, indices, condition, fallback),
                List.of(gathered, doubled, choice, shape, size, locations),
                List.of(selected, shape.outputs().getFirst(), size.outputs().getFirst(), locations.outputs().getFirst()));
        var nativePath = directory.resolve("selectors.synmodel");
        Artifacts.save(nativePath, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var loaded = Artifacts.loadCurrent(nativePath);
        var exported = directory.resolve("selectors.onnx");
        Onnx.write(exported, loaded);
        var models = List.of(loaded, Onnx.read(exported));
        var labels = StringTensorValue.of(Shape.of(2, 3), List.of("猫\0", "", "b", "c", "d", ""));
        for (int selectedRow : new int[]{0, 1}) {
            byte[] mask = new byte[2];
            mask[selectedRow] = 1;
            check(models, List.of(labels, HostValue.longs(Shape.of(2), -1, 0),
                    HostValue.copyOf(dense(DataType.BOOL, 2, 1).descriptor(), mask),
                    StringTensorValue.of(Shape.scalar(), List.of(""))), values -> {
                assertEquals(selectedRow == 0 ? List.of("b", "猫\0", "b", "猫\0", "", "", "", "")
                        : List.of("", "", "", "", "", "c", "", "c"), ((StringTensorValue) values.getFirst()).strings());
                assertArrayEquals(new long[]{4}, ((HostValue) values.get(1)).toLongArray());
                assertArrayEquals(new long[]{8}, ((HostValue) values.get(2)).toLongArray());
                assertArrayEquals(selectedRow == 0 ? new long[]{0, 0, 0, 0, 0, 1, 2, 3} : new long[]{1, 1, 1, 3},
                        ((HostValue) values.getLast()).toLongArray());
            });
        }
        OnnxConformance.checkNativeExport(exported, "native-host-selectors");
    }

    private static ValueType.Text textType(long... shape) { return new ValueType.Text(Shape.of(shape)); }

    @Test void authorsTextAndComplexCenterCropPadWithoutOnnx() throws Exception {
        var shape = Shape.of(2, 3);
        var precision = ValueType.ComplexPrecision.COMPLEX128;
        var words = new Port("words", new ValueType.Text(shape));
        var complex = new Port("complex", new ValueType.Complex(precision, shape));
        var sizes = new Port("sizes", new ValueType.Tensor(new TensorDescriptor(DataType.INT64,
                Shape.ofDimensions(new DynamicDimension("count")))));
        var axes = Optional.of(List.of(-1L));
        var textOutput = StructuredOps.centerCropPad(words, sizes, axes, "text_result");
        var complexOutput = StructuredOps.centerCropPad(complex, sizes, axes, "complex_result");
        assertThrows(IllegalArgumentException.class,
                () -> StructuredOps.centerCropPad(words, sizes, Optional.of(List.of(1L, -1L)), "bad"));
        var schema = new StateSchema(List.of());
        var root = new Block(List.of(words, complex, sizes), List.of(textOutput, complexOutput),
                List.of(textOutput.outputs().getFirst(), complexOutput.outputs().getFirst()));
        var nativePath = directory.resolve("host-crop.synmodel");
        Artifacts.save(nativePath, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)), StateSnapshot.of(schema, Map.of())));
        var loaded = Artifacts.loadCurrent(nativePath);
        var exported = directory.resolve("host-crop.onnx");
        Onnx.write(exported, loaded);
        var models = List.of(loaded, Onnx.read(exported));
        var labels = StringTensorValue.of(shape, List.of("猫\0", "β", "third", "e\u0301", "fifth", "last"));
        var lanes = new double[]{-0., 2., 3., -4., 5., 6., 7., 8., 9., 10., 11., -0.};
        var pixels = ComplexTensorValue.of(precision, shape, HostValue.doubles(Shape.of(12), lanes));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                for (int width : new int[]{4, 2, 0}) {
                    var text = new ArrayList<String>();
                    var numeric = new double[4 * width];
                    for (int row = 0; row < 2; row++) {
                        for (int col = 0; col < width; col++) text.add(col < 3 ? labels.strings().get(3 * row + col) : "");
                        System.arraycopy(lanes, 6 * row, numeric, 2 * width * row, 2 * Math.min(3, width));
                    }
                    var values = session.runValues(List.of(labels, pixels, HostValue.longs(Shape.of(1), width)));
                    var textResult = (StringTensorValue) values.getFirst();
                    var complexResult = (ComplexTensorValue) values.getLast();
                    assertEquals(Shape.of(2, width), textResult.shape());
                    assertEquals(text, textResult.strings());
                    assertEquals(Shape.of(2, width), complexResult.shape());
                    assertArrayEquals(Arrays.stream(numeric).mapToLong(Double::doubleToRawLongBits).toArray(),
                            Arrays.stream(complexResult.interleaved().toDoubleArray()).mapToLong(Double::doubleToRawLongBits).toArray());
                }
                assertThrows(IllegalArgumentException.class,
                        () -> session.runValues(List.of(labels, pixels, HostValue.longs(Shape.of(2), 0, 5))));
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-host-center-crop");
    }

    @Test void historicalFloatToTextLabelEncoderPreservesSignedZeroAndNanPayloadsThroughExport() throws Exception {
        float firstNaN = Float.intBitsToFloat(0x7fc0_0001);
        float secondNaN = Float.intBitsToFloat(0xffc0_0002);
        float unlistedNaN = Float.intBitsToFloat(0x7fc0_0003);
        var input = HostValue.floats(Shape.of(6), 0f, -0f, firstNaN, secondNaN, unlistedNaN, 7f);
        var keys = attribute("keys_floats", AttributeType.FLOATS)
                .addFloats(0f).addFloats(-0f).addFloats(firstNaN).addFloats(secondNaN);
        var words = attribute("values_strings", AttributeType.STRINGS)
                .addStrings(ByteString.copyFromUtf8("positive zero"))
                .addStrings(ByteString.copyFromUtf8("negative zero"))
                .addStrings(ByteString.copyFromUtf8("Nan 1"))
                .addStrings(ByteString.copyFromUtf8("Nan 2"));
        var graph = GraphProto.newBuilder().setName("historical-float-labels")
                .addInput(OnnxValueTypes.port("x", dense(DataType.FLOAT32, 6)))
                .addNode(node("LabelEncoder", "words", "x").setDomain(ML).addAttribute(keys).addAttribute(words)
                        .addAttribute(text("default_string", "未登録")))
                .addNode(node("LabelEncoder", "numbers", "x").setDomain(ML).addAttribute(keys)
                        .addAttribute(attribute("values_int64s", AttributeType.INTS).addAllInts(List.of(4L, 3L, 2L, 1L))))
                .addOutput(OnnxValueTypes.port("words", new ValueType.Text(Shape.of(6))))
                .addOutput(OnnxValueTypes.port("numbers", dense(DataType.INT64, 6)));
        for (int mlOpset : new int[]{2, 3}) {
            var models = roundTrip(graph, false, 18, mlOpset);
            var exported = ModelProto.parseFrom(Files.readAllBytes(directory.resolve("exported.onnx")));
            assertEquals(26L, exported.getOpsetImportList().stream().filter(v -> v.getDomain().isEmpty())
                    .findFirst().orElseThrow().getVersion());
            assertEquals(4L, exported.getOpsetImportList().stream().filter(v -> v.getDomain().equals(ML))
                    .findFirst().orElseThrow().getVersion());
            var textual = exported.getGraph().getNodeList().stream().filter(v -> v.getOpType().equals("LabelEncoder"))
                    .findFirst().orElseThrow();
            var bitCast = exported.getGraph().getNodeList().stream().filter(v -> v.getOpType().equals("BitCast")
                    && v.getOutputList().contains(textual.getInput(0))).findFirst().orElseThrow();
            assertEquals(OnnxTensor.INT32.number, bitCast.getAttribute(0).getI());
            var table = textual.getAttributeList().stream().filter(a -> a.getName().equals("keys_tensor"))
                    .findFirst().orElseThrow().getT();
            assertEquals(OnnxTensor.INT32.number, table.getDataType());
            assertEquals(List.of(0, Integer.MIN_VALUE, 0x7fc0_0001, 0xffc0_0002), table.getInt32DataList());
            check(models, List.of(input), actual -> {
                assertEquals(Shape.of(6), ((StringTensorValue) actual.get(0)).shape());
                assertEquals(List.of("positive zero", "negative zero", "Nan 1", "Nan 2", "未登録", "未登録"),
                        ((StringTensorValue) actual.get(0)).strings());
                assertArrayEquals(new long[]{4, 3, 2, 1, -1, -1}, ((HostValue) actual.get(1)).toLongArray());
            });
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, boolean external) throws Exception {
        return roundTrip(graph, external, 20);
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, boolean external, int opset) throws Exception {
        return roundTrip(graph, external, opset, 4);
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, boolean external, int opset, int mlOpset) throws Exception {
        var source = directory.resolve("source.onnx");
        var model = ModelProto.newBuilder().setIrVersion(OnnxExport.irVersion(opset)).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(ML).setVersion(mlOpset));
        Files.write(source, model.build().toByteArray());
        var nativeFile = directory.resolve("model.synmodel");
        Artifacts.save(nativeFile, Onnx.read(source));
        var snapshot = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, snapshot, external ? Onnx.WeightStorage.EXTERNAL : Onnx.WeightStorage.EMBEDDED);
        if (external) {
            var wire = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
            if (wire.getSparseInitializerCount() > 0) {
                var stored = wire.getSparseInitializer(0).getValues();
                assertEquals(stored.getDataType() == OnnxValueTypes.STRING ? TensorProto.DataLocation.DEFAULT
                        : TensorProto.DataLocation.EXTERNAL, stored.getDataLocation());
                assertEquals(TensorProto.DataLocation.EXTERNAL, wire.getSparseInitializer(0).getIndices().getDataLocation());
            } else assertEquals(TensorProto.DataLocation.EXTERNAL, wire.getInitializer(0).getDataLocation());
        }
        return List.of(snapshot, Onnx.read(exported));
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

    private static ValueType.Tensor dense(DataType dtype, long... dimensions) {
        return new ValueType.Tensor(new TensorDescriptor(dtype, Shape.of(dimensions)));
    }
    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }
    private static AttributeProto.Builder attribute(String name, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }
    private static AttributeProto.Builder text(String name, String value) {
        return attribute(name, AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }
}
