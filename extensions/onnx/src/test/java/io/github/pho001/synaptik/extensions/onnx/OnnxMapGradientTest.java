package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.InferenceSession;
import io.github.pho001.synaptik.execution.MapValue;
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
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxMapGradientTest {
    private static final String ML = "ai.onnx.ml";
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final Onnx.ExportOptions ADJOINTS = new Onnx.ExportOptions(true, false);
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final Shape SCALAR = Shape.scalar();
    @TempDir Path directory;

    @Test void differentiatesReorderedStringVocabularyWithZeroFillAndRuntimeRowSelection() throws Exception {
        var shape = Shape.ofDimensions(new StaticDimension(2), OnnxValueTypes.unknown());
        var graph = GraphProto.newBuilder().setName("map_gradient_vocabulary")
                .addInput(floatPort("x", shape)).addInput(floatPort("point", shape))
                .addInput(valueInfo("row", OnnxTensor.INT32.descriptor(Shape.of(1))))
                .addInput(valueInfo("at", OnnxTensor.INT32.descriptor(Shape.of(1))))
                .addValueInfo(floatPort("projected", Shape.of(1, 3)))
                .addNode(ml("ZipMap", "maps", "x").addAttribute(strings("classlabels_strings", "kočka", "雪")))
                .addNode(node("SequenceAt", "selected", "maps", "row"))
                .addNode(node("Identity", "alias", "selected"))
                .addNode(node("Optional", "boxed", "alias"))
                .addNode(node("Identity", "box_alias", "boxed"))
                .addNode(node("OptionalGetElement", "unboxed", "box_alias"))
                .addNode(ml("DictVectorizer", "projected", "unboxed")
                        .addAttribute(strings("string_vocabulary", "雪", "missing", "kočka")));
        addLoss(graph, Shape.of(1, 3), 2, 37, -3);
        graph.addNode(gradient(List.of("x"), List.of("row"), "point", "at")).addOutput(floatPort("derivative", shape));
        var original = HostValue.floats(Shape.of(2, 2), 99, 99, 99, 99);
        var point = HostValue.floats(Shape.of(2, 2), 1, 2, 5, 7);
        var wrongWidth = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 5, 7, 11);
        bothCpus(graph, ADJOINTS, List.of(
                new Example(List.of(original, point, index(0), index(-1)), new float[]{0, 0, 6, -4}),
                new Example(List.of(original, point, index(0), index(-2)), new float[]{-6, 4, 0, 0})), List.of(
                new Rejection(List.of(original, point, index(0), index(-3)), "SequenceAt position is out of bounds"),
                new Rejection(List.of(original, wrongWidth, index(0), index(-1)), "ZipMap label count")));
    }

    @Test void differentiatesDenseCastMapInExactSignedKeyOrder() throws Exception {
        castMap((1L << 55) + 1, -17, false, 2, -3);
    }

    @Test void differentiatesSparseCastMapWithoutGivingMissingSlotsCotangents() throws Exception {
        castMap(3, 0, true, 2, 37, 59, -3);
    }

    private void castMap(long first, long second, boolean sparse, float... weights) throws Exception {
        var shape = Shape.of(2);
        var cast = ml("CastMap", "projected", "selected");
        if (sparse) cast.addAttribute(text("map_form", "SPARSE")).addAttribute(integer("max_map", weights.length));
        var graph = GraphProto.newBuilder().setName("map_gradient_cast")
                .addInput(floatPort("x", shape)).addInput(floatPort("point", shape))
                .addInitializer(tensor("last", OnnxTensor.INT64, SCALAR).addInt64Data(-1))
                .addNode(ml("ZipMap", "maps", "x").addAttribute(ints("classlabels_int64s", first, second)))
                .addNode(node("SequenceAt", "selected", "maps", "last"))
                .addNode(cast);
        addLoss(graph, Shape.of(weights.length), weights);
        graph.addNode(gradient(List.of("x"), List.of(), "point")).addOutput(floatPort("derivative", shape));
        bothCpus(graph, ADJOINTS, List.of(new Example(List.of(HostValue.floats(shape, 19, 3), HostValue.floats(shape, 5, 7)),
                new float[]{6, -4})), List.of());
    }

    @Test void doesNotDropZipMapKeysOutsideTheVocabulary() throws Exception {
        var shape = Shape.of(2);
        var graph = GraphProto.newBuilder().setName("map_gradient_invalid_vocabulary")
                .addInput(floatPort("x", shape))
                .addInitializer(tensor("row", OnnxTensor.INT64, SCALAR).addInt64Data(0))
                .addNode(ml("ZipMap", "maps", "x").addAttribute(ints("classlabels_int64s", 3, 5)))
                .addNode(node("SequenceAt", "selected", "maps", "row"))
                .addNode(ml("DictVectorizer", "projected", "selected").addAttribute(ints("int64_vocabulary", 3, 7)));
        addLoss(graph, shape, 1, 2);
        graph.addNode(gradient(List.of("x"), List.of(), "x")).addOutput(floatPort("derivative", shape));
        var failure = assertThrows(IOException.class, () -> Onnx.read(source(graph)));
        assertTrue(failure.getMessage().contains("DictVectorizer vocabulary does not contain key: 5"), failure::getMessage);
    }

    @Test void treatsAReplacementMapInZsAsFixed() throws Exception {
        var map = new ValueType.Associative(ValueType.KeyType.INT64, new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var graph = GraphProto.newBuilder().setName("map_gradient_dense_cut")
                .addInput(floatPort("x", SCALAR)).addInput(floatPort("point", SCALAR))
                .addInput(OnnxValueTypes.port("features", map))
                .addInput(OnnxValueTypes.port("evaluation", map))
                .addNode(ml("DictVectorizer", "projected", "features").addAttribute(ints("int64_vocabulary", -5, 2)))
                .addNode(node("ReduceSum", "coefficient", "projected").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "coefficient"))
                .addOutput(floatPort("derivative", SCALAR));
        graph.addNode(gradient(List.of("x"), List.of("features"), "point", "evaluation"));
        var primal = MapValue.of(map, Map.of(-5L, HostValue.floats(SCALAR, 17)));
        var point = MapValue.of(map, Map.of(2L, HostValue.floats(SCALAR, -11)));
        var invalid = MapValue.of(map, Map.of(-3L, HostValue.floats(SCALAR, 1)));
        bothCpus(graph, Onnx.ExportOptions.DEFAULT, List.of(new Example(List.of(HostValue.floats(SCALAR, 19), HostValue.floats(SCALAR, 3),
                primal, point), new float[]{-11})), List.of(new Rejection(
                List.of(HostValue.floats(SCALAR, 19), HostValue.floats(SCALAR, 3), primal, invalid),
                "DictVectorizer vocabulary does not contain key: -3")));
    }

    @Test void returnsOneJacobianSlicePerStringKeyAndADenseGradientInOutputOrder() throws Exception {
        var map = new ValueType.Associative(ValueType.KeyType.STRING,
                new ValueType.Tensor(OnnxTensor.FLOAT64.descriptor(SCALAR)));
        var jacobian = new ValueType.Associative(map.key(),
                new ValueType.Tensor(OnnxTensor.FLOAT64.descriptor(Shape.of(1, 3))));
        var graph = GraphProto.newBuilder().setName("map_gradient_jacobian")
                .addInput(OnnxValueTypes.port("features", map)).addInput(OnnxValueTypes.port("evaluation", map))
                .addInput(valueInfo("scale", OnnxTensor.FLOAT64.descriptor(SCALAR)))
                .addValueInfo(valueInfo("projected", OnnxTensor.FLOAT64.descriptor(Shape.of(1, 3))))
                .addNode(node("Optional", "wrapped", "features"))
                .addNode(node("Identity", "box_alias", "wrapped"))
                .addNode(node("OptionalGetElement", "present", "box_alias"))
                .addNode(ml("DictVectorizer", "projected", "present")
                        .addAttribute(strings("string_vocabulary", "雪", "kočka", "missing")))
                .addNode(node("Mul", "loss", "projected", "scale"))
                .addNode(gradient(List.of("features", "scale"), List.of(), "evaluation", "scale").addOutput("d_scale"))
                .addOutput(OnnxValueTypes.port("derivative", jacobian))
                .addOutput(valueInfo("d_scale", OnnxTensor.FLOAT64.descriptor(Shape.of(1, 3))));
        var original = MapValue.of(map, Map.of("kočka", HostValue.doubles(SCALAR, 5)));
        var point = MapValue.of(map, Map.of("雪", HostValue.doubles(SCALAR, 7), "kočka", HostValue.doubles(SCALAR, 11)));
        var other = MapValue.of(map, Map.of("missing", HostValue.doubles(SCALAR, -2)));
        eachCpu(graph, ADJOINTS, session -> {
            var result = session.runValues(List.of(original, point, HostValue.doubles(SCALAR, 3)));
            var values = ((MapValue) result.getFirst()).entries();
            assertEquals(point.entries().keySet(), values.keySet());
            assertArrayEquals(new double[]{3, 0, 0}, ((HostValue) values.get("雪")).toDoubleArray(), 0);
            assertArrayEquals(new double[]{0, 3, 0}, ((HostValue) values.get("kočka")).toDoubleArray(), 0);
            assertArrayEquals(new double[]{7, 11, 0}, ((HostValue) result.get(1)).toDoubleArray(), 0);
            result = session.runValues(List.of(original, other, HostValue.doubles(SCALAR, 9)));
            values = ((MapValue) result.getFirst()).entries();
            assertEquals(other.entries().keySet(), values.keySet());
            assertArrayEquals(new double[]{0, 0, 9}, ((HostValue) values.get("missing")).toDoubleArray(), 0);
            assertArrayEquals(new double[]{0, 0, -2}, ((HostValue) result.get(1)).toDoubleArray(), 0);
        });
    }

    @Test void accumulatesDenseAndSparseCastMapPathsAndPreservesEmptyKeySets() throws Exception {
        var map = new ValueType.Associative(ValueType.KeyType.INT64, new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var graph = GraphProto.newBuilder().setName("map_gradient_cast_paths")
                .addInput(OnnxValueTypes.port("features", map)).addInput(OnnxValueTypes.port("evaluation", map))
                .addNode(ml("CastMap", "dense", "features"))
                .addNode(ml("CastMap", "sparse", "features").addAttribute(text("map_form", "SPARSE"))
                        .addAttribute(integer("max_map", 4)))
                .addNode(node("ReduceSum", "sum", "dense").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "square", "sum", "sum"))
                .addInitializer(tensor("weights", FLOAT, Shape.of(4)).addAllFloatData(List.of(2f, 7f, -3f, -4f)))
                .addNode(node("Mul", "weighted", "weights", "sparse"))
                .addNode(node("ReduceSum", "sparse_sum", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "loss", "square", "sparse_sum"))
                .addNode(gradient(List.of("features"), List.of(), "evaluation"))
                .addOutput(OnnxValueTypes.port("derivative", map));
        var original = MapValue.of(map, Map.of(1L, HostValue.floats(SCALAR, 99)));
        var point = MapValue.of(map, Map.of(3L, HostValue.floats(SCALAR, 7), 0L, HostValue.floats(SCALAR, 5)));
        var empty = MapValue.of(map, Map.of());
        var invalid = MapValue.of(map, Map.of(-1L, HostValue.floats(SCALAR, 5)));
        eachCpu(graph, ADJOINTS, session -> {
            var result = (MapValue) session.runValues(List.of(original, point)).getFirst();
            assertEquals(point.entries().keySet(), result.entries().keySet());
            assertArrayEquals(new float[]{26}, ((HostValue) result.entries().get(0L)).toFloatArray(), 0);
            assertArrayEquals(new float[]{20}, ((HostValue) result.entries().get(3L)).toFloatArray(), 0);
            assertTrue(((MapValue) session.runValues(List.of(original, empty)).getFirst()).entries().isEmpty());
            var failure = assertThrows(IllegalArgumentException.class, () -> session.runValues(List.of(original, invalid)));
            assertTrue(failure.getMessage().contains("CastMap key is outside the sparse output"), failure::getMessage);
        });
    }

    @Test void denseCastMapJacobianFollowsSignedKeyOrderAndHandlesAnEmptyTarget() throws Exception {
        var map = new ValueType.Associative(ValueType.KeyType.INT64, new ValueType.Tensor(FLOAT.descriptor(SCALAR)));
        var jacobian = new ValueType.Associative(map.key(),
                new ValueType.Tensor(FLOAT.descriptor(Shape.ofDimensions(OnnxValueTypes.unknown()))));
        var graph = GraphProto.newBuilder().setName("map_gradient_dense_jacobian")
                .addInput(OnnxValueTypes.port("features", map)).addInput(OnnxValueTypes.port("evaluation", map))
                .addNode(ml("CastMap", "loss", "features"))
                .addNode(gradient(List.of("features"), List.of(), "evaluation"))
                .addOutput(OnnxValueTypes.port("derivative", jacobian));
        long low = Long.MIN_VALUE + 17, high = (1L << 61) + 1;
        var point = MapValue.of(map, Map.of(high, HostValue.floats(SCALAR, 11), low, HostValue.floats(SCALAR, 7)));
        var empty = MapValue.of(map, Map.of());
        eachCpu(graph, ADJOINTS, session -> {
            var result = (MapValue) session.runValues(List.of(empty, point)).getFirst();
            assertEquals(point.entries().keySet(), result.entries().keySet());
            assertArrayEquals(new float[]{1, 0}, ((HostValue) result.entries().get(low)).toFloatArray(), 0);
            assertArrayEquals(new float[]{0, 1}, ((HostValue) result.entries().get(high)).toFloatArray(), 0);
            assertTrue(((MapValue) session.runValues(List.of(point, empty)).getFirst()).entries().isEmpty());
        });
    }

    @Test void nativeLowPrecisionMapAdjointsRetainRuntimeKeysAndScalarStorage() throws Exception {
        for (var precision : List.of(DataType.FLOAT16, DataType.BFLOAT16))
            checkLowPrecisionMapAdjoint(precision, ValueType.KeyType.STRING);
        checkLowPrecisionMapAdjoint(DataType.FLOAT16, ValueType.KeyType.UINT64);
    }

    private void checkLowPrecisionMapAdjoint(DataType precision, ValueType.KeyType keys) throws Exception {
        boolean unsigned = keys == ValueType.KeyType.UINT64;
        var dtype = new ValueType.Tensor(new TensorDescriptor(precision, SCALAR));
        var map = new ValueType.Associative(keys, dtype);
        var point = new StructuredGraph.Port("point", map);
        var packed = CollectionAdjoints.packMap(point.name(), map, "lanes");
        var kernel = StructuredOps.kernel(packed.outputs(), List.of("dense_gradient"), args -> {
            var lanes = args.getFirst();
            var work = lanes.cast(DataType.FLOAT32);
            var order = RuntimeShapeOps.iota(RuntimeShapeOps.extent(lanes, 0), lanes.descriptor().shape())
                    .add(ScalarValue.int64(1)).cast(DataType.FLOAT32);
            return List.of(Autograd.grad(work.mul(work).mul(order).sum(), lanes));
        });
        var dense = kernel.outputs().getFirst();
        var unpacked = CollectionAdjoints.unpackMap(point.name(), map, dense.name(), (ValueType.Tensor) dense.type(), "dx");
        var block = new StructuredGraph.Block(List.of(point), List.of(packed, kernel, unpacked), unpacked.outputs());
        var schema = new StateSchema(List.of());
        var artifact = new ModelArtifact(ModelProgram.structured(new StructuredGraph(block, schema)), StateSnapshot.of(schema, Map.of()));
        var fileName = precision.name() + "-" + keys.name();
        var nativePath = directory.resolve(fileName + ".synmodel");
        var wire = directory.resolve(fileName + ".onnx");
        Artifacts.save(nativePath, artifact);
        var restored = Artifacts.loadCurrent(nativePath);
        assertThrows(IOException.class, () -> Onnx.writeNew(wire, restored, Onnx.WeightStorage.AUTO));
        assertTrue(Files.notExists(wire));
        Onnx.writeNew(wire, restored, Onnx.WeightStorage.AUTO, ADJOINTS);
        var imported = Onnx.read(wire);
        Object negative = unsigned ? -1L : "negative";
        Object fraction = unsigned ? 7L : "fraction";
        var entries = new LinkedHashMap<Object, HostValue>();
        entries.put(negative, lowScalar(precision, -2));
        if (unsigned) entries.put(Long.MIN_VALUE, lowScalar(precision, 2));
        entries.put(fraction, lowScalar(precision, 1.5f));
        var values = MapValue.of(map, entries);
        var expected = unsigned ? Map.of(negative, -12f, Long.MIN_VALUE, 8f, fraction, 3f)
                : Map.of(negative, -4f, fraction, 6f);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(restored, imported))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    var dx = (MapValue) session.runValues(List.of(values)).getFirst();
                    assertEquals(expected.keySet(), dx.entries().keySet(), provider);
                    assertEquals(dtype, dx.type().element(), provider);
                    for (var entry : expected.entrySet()) assertArrayEquals(lowScalar(precision, entry.getValue()).toByteArray(),
                            ((HostValue) dx.entries().get(entry.getKey())).toByteArray(), provider);
                    var empty = (MapValue) session.runValues(List.of(MapValue.of(map, Map.of()))).getFirst();
                    assertTrue(empty.entries().isEmpty(), provider);
                }
        }
    }

    @Test void nativeRaggedMapAdjointPrefixesObjectiveAxesAndKeepsEveryKey() throws Exception {
        var dtype = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var map = new ValueType.Associative(ValueType.KeyType.INT64, dtype);
        var point = new StructuredGraph.Port("point", map);
        var names = new AtomicInteger();
        var block = StructuredAdjoints.mapJacobianAt(List.of(new StructuredAdjoints.MapPoint(point, List.of())),
                List.of(), List.of(0), List.of("dx"), (maps, ignored) -> {
                    var x = maps.getFirst().getFirst();
                    return Tensor.stack(0, x.mul(x).sum(), x.mul(ScalarValue.float32(3)).sum());
                }, () -> "work_" + names.getAndIncrement());
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(ModelProgram.structured(new StructuredGraph(block, schema)), StateSnapshot.of(schema, Map.of()));
        var nativePath = directory.resolve("ragged-map.synmodel");
        Artifacts.save(nativePath, model);
        var restored = Artifacts.loadCurrent(nativePath);
        var wire = directory.resolve("ragged-map.onnx");
        Onnx.writeNew(wire, restored, Onnx.WeightStorage.AUTO, ADJOINTS);
        var imported = Onnx.read(wire);
        var source = MapValue.of(map, Map.of(-2L, HostValue.floats(Shape.of(1, 2), -1, 3),
                0L, HostValue.floats(Shape.of(0, 3)), 8L, HostValue.floats(Shape.of(1), 4)));
        var expected = Map.of(-2L, HostValue.floats(Shape.of(2, 1, 2), -2, 6, 3, 3),
                0L, HostValue.floats(Shape.of(2, 0, 3)), 8L, HostValue.floats(Shape.of(2, 1), 8, 3));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var candidate : List.of(restored, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    var result = (MapValue) session.runValues(List.of(source)).getFirst();
                    assertEquals(expected.keySet(), result.entries().keySet(), provider);
                    for (var entry : expected.entrySet()) {
                        var value = (HostValue) result.entries().get(entry.getKey());
                        assertEquals(entry.getValue().descriptor(), value.descriptor(), provider);
                        assertArrayEquals(entry.getValue().toFloatArray(), value.toFloatArray(), 0, provider);
                    }
                    var empty = (MapValue) session.runValues(List.of(MapValue.of(map, Map.of()))).getFirst();
                    assertTrue(empty.entries().isEmpty(), provider);
                }
        }
    }

    @Test void wireGradientOfMapPackUsesTheReplacementKeysAndMemberShapes() throws Exception {
        var member = new ValueType.Tensor(FLOAT.descriptor(Shape.unranked()));
        var map = new ValueType.Associative(ValueType.KeyType.INT64, member);
        var graph = GraphProto.newBuilder().setName("map_pack_gradient")
                .addInput(OnnxValueTypes.port("parameter", map)).addInput(OnnxValueTypes.port("point", map))
                .addNode(node("Optional", "wrapped", "parameter"))
                .addNode(node("Identity", "box_alias", "wrapped"))
                .addNode(node("OptionalGetElement", "visible", "box_alias"))
                .addNode(node("MapPack", "packed", "visible").setDomain(OnnxMapAdjointOps.DOMAIN))
                .addNode(node("Mul", "squares", "packed", "packed"))
                .addNode(node("ReduceSum", "loss", "squares").addAttribute(integer("keepdims", 0)))
                .addNode(gradient(List.of("parameter"), List.of(), "point"))
                .addOutput(OnnxValueTypes.port("derivative", map));
        var original = MapValue.of(map, Map.of(-11L, HostValue.floats(SCALAR, 91)));
        var point = MapValue.of(map, Map.of(5L, HostValue.floats(Shape.of(2), -2, 3),
                7L, HostValue.floats(Shape.of(0, 2))));
        eachCpu(graph, ADJOINTS, session -> {
            var result = (MapValue) session.runValues(List.of(original, point)).getFirst();
            assertEquals(point.entries().keySet(), result.entries().keySet());
            var vector = (HostValue) result.entries().get(5L);
            var empty = (HostValue) result.entries().get(7L);
            assertEquals(Shape.of(2), vector.descriptor().shape());
            assertArrayEquals(new float[]{-4, 6}, vector.toFloatArray(), 0);
            assertEquals(Shape.of(0, 2), empty.descriptor().shape());
        });
    }

    @Test void gradientUsesPackedValuesFromAFixedReplacementMap() throws Exception {
        var type = new ValueType.Associative(ValueType.KeyType.INT64, new ValueType.Tensor(FLOAT.descriptor(Shape.unranked())));
        var graph = GraphProto.newBuilder().setName("fixed_map_pack")
                .addInput(floatPort("x", SCALAR))
                .addInput(OnnxValueTypes.port("features", type)).addInput(OnnxValueTypes.port("point", type))
                .addNode(node("MapPack", "packed", "features").setDomain(OnnxMapAdjointOps.DOMAIN))
                .addNode(node("ReduceSum", "coefficient", "packed").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "x", "coefficient"))
                .addNode(gradient(List.of("x"), List.of("features"), "x", "point"))
                .addOutput(floatPort("derivative", SCALAR));
        var original = MapValue.of(type, Map.of(2L, HostValue.floats(SCALAR, 91)));
        var point = MapValue.of(type, Map.of(5L, HostValue.floats(Shape.of(2), -2, 3), 7L, HostValue.floats(SCALAR, 6)));
        eachCpu(graph, ADJOINTS, session -> {
            var result = (HostValue) session.runValues(List.of(HostValue.floats(SCALAR, 11), original, point)).getFirst();
            assertArrayEquals(new float[]{7}, result.toFloatArray(), 0);
        });
    }

    private static HostValue lowScalar(DataType type, float value) {
        short bits = type == DataType.FLOAT16 ? Float16Bits.fromFloat(value) : BFloat16Bits.fromFloat(value);
        return HostValue.copyOf(new TensorDescriptor(type, SCALAR), MemorySegment.ofArray(new short[]{bits}));
    }

    private static void addLoss(GraphProto.Builder graph, Shape weightShape, float... weights) {
        var initializer = tensor("weights", FLOAT, weightShape);
        for (float weight : weights) initializer.addFloatData(weight);
        graph.addInitializer(initializer).addNode(node("Mul", "weighted", "projected", "weights"))
                .addNode(node("ReduceSum", "sum", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(node("Mul", "loss", "sum", "sum"));
    }

    private Path source(GraphProto.Builder graph) throws Exception {
        var source = directory.resolve("source.onnx");
        var model = ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(ML).setVersion(1))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1));
        if (graph.getNodeList().stream().anyMatch(OnnxMapAdjointOps::matches))
            model.addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(OnnxMapAdjointOps.DOMAIN).setVersion(OnnxMapAdjointOps.VERSION));
        Files.write(source, model.build().toByteArray());
        return source;
    }

    private void bothCpus(GraphProto.Builder graph, Onnx.ExportOptions options, List<Example> examples,
                          List<Rejection> rejections) throws Exception {
        eachCpu(graph, options, session -> {
            for (var example : examples) {
                var result = (HostValue) session.runValues(example.inputs()).getFirst();
                assertArrayEquals(example.derivative(), result.toFloatArray(), 0f);
            }
            for (var rejection : rejections) {
                var failure = assertThrows(IllegalArgumentException.class, () -> session.runValues(rejection.inputs()));
                assertTrue(failure.getMessage().contains(rejection.message()), failure::getMessage);
            }
        });
    }

    private void eachCpu(GraphProto.Builder graph, Onnx.ExportOptions options, Consumer<InferenceSession> check) throws Exception {
        var artifact = directory.resolve("gradient.synmodel");
        Artifacts.save(artifact, Onnx.read(source(graph)));
        var nativeModel = Artifacts.loadCurrent(artifact);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, nativeModel, Onnx.WeightStorage.AUTO, options);
        var variants = List.of(nativeModel, Onnx.read(exported));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (var model : variants) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        check.accept(session);
                    }
                }
            }
        }
    }

    private record Example(List<Value> inputs, float[] derivative) {}
    private record Rejection(List<Value> inputs, String message) {}

    private static HostValue index(int value) { return HostValue.ints(Shape.of(1), value); }
    private static ValueInfoProto.Builder floatPort(String name, Shape shape) { return valueInfo(name, FLOAT.descriptor(shape)); }
    private static NodeProto.Builder ml(String operator, String output, String input) { return node(operator, output, input).setDomain(ML); }

    private static NodeProto.Builder gradient(List<String> xs, List<String> zs, String... arguments) {
        return NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient").addAllInput(List.of(arguments))
                .addOutput("derivative").addAttribute(text("y", "loss"))
                .addAttribute(strings("xs", xs.toArray(String[]::new))).addAttribute(strings("zs", zs.toArray(String[]::new)));
    }

    private static AttributeProto.Builder text(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }

    private static AttributeProto.Builder strings(String name, String... values) {
        var attribute = AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS);
        for (String value : values) attribute.addStrings(ByteString.copyFromUtf8(value));
        return attribute;
    }

    private static AttributeProto.Builder ints(String name, long... values) {
        var attribute = AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS);
        for (long value : values) attribute.addInts(value);
        return attribute;
    }
}
