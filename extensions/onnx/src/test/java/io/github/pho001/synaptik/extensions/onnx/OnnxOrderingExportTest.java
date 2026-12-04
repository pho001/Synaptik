package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.ops.ActivationOps;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.stream.IntStream;
import java.util.Arrays;
import java.util.Locale;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxOrderingExportTest {
    @TempDir Path directory;

    @Test void int64OrderingPreservesExtremeValuesBoundaryTiesAndUnsortedSourceOrder() throws Exception {
        var shape = Shape.of(6);
        var input = Tensor.input(DataType.INT64, shape);
        var sorted = input.topK(3, 0, true, true);
        var originalOrder = input.topK(3, 0, true, false);
        var zero = input.topK(0, 0);
        long min = Long.MIN_VALUE, max = Long.MAX_VALUE, next = max - 1;
        var empty = HostValue.longs(Shape.of(0));
        check(input, List.of(input.sort(0), input.argsort(0), input.argMin(0),
                        input.argMin(0, true, ArgExtremaTiePolicy.LAST_INDEX), sorted.values(), sorted.indices(),
                        originalOrder.values(), originalOrder.indices(), zero.values(), zero.indices()),
                Onnx.OPSET, new Sample(HostValue.longs(shape, next, min, max, next, next, min), List.of(
                        HostValue.longs(shape, min, min, next, next, next, max), HostValue.longs(shape, 1, 5, 0, 3, 4, 2),
                        HostValue.longs(Shape.scalar(), 1), HostValue.longs(Shape.of(1), 5),
                        HostValue.longs(Shape.of(3), max, next, next), HostValue.longs(Shape.of(3), 2, 0, 3),
                        HostValue.longs(Shape.of(3), next, max, next), HostValue.longs(Shape.of(3), 0, 2, 3), empty, empty)));
    }

    @Test void floatOrderingKeepsSignedZerosSubnormalsAndOriginalNanBits() throws Exception {
        var shape = Shape.of(7);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var top = input.topK(4, 0, true, true);
        double firstNaN = Double.longBitsToDouble(0x7ff800000000002aL);
        double lastNaN = Double.longBitsToDouble(0xfff800000000003bL);
        double tiny = Double.MIN_VALUE;
        check(input, List.of(input.sort(0), input.argsort(0), input.argMin(0),
                        input.argMax(0, false, ArgExtremaTiePolicy.LAST_INDEX), top.values(), top.indices()),
                26, new Sample(HostValue.doubles(shape, firstNaN, 0.0, -0.0, 1.0, lastNaN, tiny, -tiny), List.of(
                        HostValue.doubles(shape, -tiny, -0.0, 0.0, tiny, 1.0, firstNaN, lastNaN),
                        HostValue.longs(shape, 6, 2, 1, 5, 3, 0, 4),
                        HostValue.longs(Shape.scalar(), 0), HostValue.longs(Shape.scalar(), 4),
                        HostValue.doubles(Shape.of(4), firstNaN, lastNaN, 1.0, tiny), HostValue.longs(Shape.of(4), 0, 4, 3, 5))));
    }

    @Test void symbolicSortKeepsNamedExtentAndDoesNotSelectTheSentinel() throws Exception {
        var input = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("n")));
        long min = Long.MIN_VALUE, max = Long.MAX_VALUE;
        var empty = HostValue.longs(Shape.of(0));
        var shape = Shape.of(4);
        check(input, List.of(input.sort(0, true), input.argsort(0)), Onnx.OPSET,
                new Sample(empty, List.of(empty, empty)),
                new Sample(HostValue.longs(shape, max, min, max, min), List.of(
                        HostValue.longs(shape, max, max, min, min), HostValue.longs(shape, 1, 3, 0, 2))));
        OnnxConformance.checkNativeExport(directory.resolve("ordering.onnx"), "native-symbolic-sort");
    }

    @Test void binary32OrderingKeepsSubnormalsAndRespectsEachZerosTiePolicy() throws Exception {
        var shape = Shape.of(2, 4);
        var source = Tensor.input(DataType.FLOAT32, shape);
        var nativeTop = source.topK(2, 1);
        var onnxTop = ReductionOps.orderedKey(source, true, true).topK(2, 1);
        var tiny = Float.intBitsToFloat(1);
        var resultShape = Shape.of(2, 2);
        check(source, List.of(nativeTop.values(), nativeTop.indices(),
                        source.gatherElements(onnxTop.indices(), 1), onnxTop.indices()),
                26, new Sample(HostValue.floats(shape, 0, -0.0f, tiny, -tiny, -0.0f, 0, -0.0f, 0), List.of(
                        HostValue.floats(resultShape, tiny, 0, 0, 0), HostValue.longs(resultShape, 2, 0, 1, 3),
                        HostValue.floats(resultShape, tiny, 0, -0.0f, 0), HostValue.longs(resultShape, 2, 0, 0, 1))));
        OnnxConformance.checkNativeExport(directory.resolve("ordering.onnx"), "native-stored-order");
    }

    @Test void runtimeTopKCotangentsFollowTheSavedOrderAndBoundaryTies() throws Exception {
        var shape = Shape.of(2, 4);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var k = Tensor.input(DataType.INT64, Shape.of(1));
        var top = RuntimeShapeOps.topK(data.sort(0), k, -1, true, false);
        var seed = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(shape.dimension(0), new DynamicDimension("seed_width")));
        var cotangent = RuntimeShapeOps.reshape(seed, RuntimeShapeOps.shape(seed), true, top.values().descriptor().shape());
        var gradient = Autograd.vjp(top.values(), cotangent).get(data);
        var jacobian = Autograd.jacobian(top.values(), List.of(data), Set.of()).getFirst();
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(top.indices(), gradient, jacobian))
                .withInputs(List.of(data, k, seed)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "k", "seed"), List.of("selected", "gradient", "jacobian"));
        var saved = directory.resolve("runtime-ordering.synmodel");
        var wire = directory.resolve("runtime-ordering.onnx");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(saved);
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var values = HostValue.floats(shape, 3, 7, 7, 2, 1, 9, 4, 7);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                for (int count : new int[]{2, 3}) {
                    var two = count == 2;
                    var upstream = two ? new float[]{2, -3, 4, 5} : new float[]{2, -3, 7, 4, 5, -8};
                    var feed = List.of(values, HostValue.longs(Shape.of(1), count), HostValue.floats(Shape.of(2, count), upstream));
                    var actual = session.run(feed);
                    assertArrayEquals(two ? new long[]{1, 2, 1, 2} : new long[]{1, 2, 3, 1, 2, 3},
                            actual.getFirst().toLongArray(), backend);
                    assertArrayEquals(two ? new float[]{0, 2, 5, 0, 0, 4, -3, 0} : new float[]{0, 2, 5, 7, 0, 4, -3, -8},
                            actual.get(1).toFloatArray(), 0, backend);
                    int[] source = two ? new int[]{1, 6, 5, 2} : new int[]{1, 6, 3, 5, 2, 7};
                    var expected = new float[source.length * 8];
                    for (int i = 0; i < source.length; i++) expected[i * 8 + source[i]] = 1;
                    assertEquals(Shape.of(2, count, 2, 4), actual.getLast().descriptor().shape(), backend);
                    assertArrayEquals(expected, actual.getLast().toFloatArray(), 0, backend);
                }
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(values,
                        HostValue.longs(Shape.of(1), 5), HostValue.floats(Shape.of(2, 5), new float[10]))), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-topk-adjoints");
    }

    @Test void exportsNativeTopKWithRuntimeRankAndFixedEmptySelection() throws Exception {
        var shape = Shape.of(8);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var count = Tensor.input(DataType.INT64, Shape.of(1));
        var rankedAtRuntime = RuntimeShapeOps.reshape(data, sizes, true);
        var top = RuntimeShapeOps.topK(rankedAtRuntime, count, 1, true, true);
        var selected = RuntimeShapeOps.flatten(top.indices(), 0).squeeze(0);
        var empty = RuntimeShapeOps.shape(rankedAtRuntime.topK(0, 1).indices());
        var gradient = Autograd.grad(top.values().sum(), data);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(selected, empty, gradient))
                .withInputs(List.of(data, sizes, count)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "sizes", "k"), List.of("selected", "empty_shape", "gradient"));
        var saved = directory.resolve("runtime-rank-topk.synmodel");
        var wire = directory.resolve("runtime-rank-topk.onnx");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(saved);
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var values = HostValue.floats(shape, 0, -0.0f, 1, -1, 0, 0, 4, 2);
        var k = HostValue.longs(Shape.of(1), 2);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var two = session.run(List.of(values, HostValue.longs(Shape.of(2), 2, 4), k));
                assertArrayEquals(new long[]{2, 0, 2, 3}, two.get(0).toLongArray(), backend);
                assertArrayEquals(new long[]{2, 0}, two.get(1).toLongArray(), backend);
                assertArrayEquals(new float[]{1, 0, 1, 0, 0, 0, 1, 1}, two.get(2).toFloatArray(), 0, backend);
                var three = session.run(List.of(values, HostValue.longs(Shape.of(3), 1, 4, 2), k));
                assertArrayEquals(new long[]{3, 3, 1, 2}, three.get(0).toLongArray(), backend);
                assertArrayEquals(new long[]{1, 0, 2}, three.get(1).toLongArray(), backend);
                assertArrayEquals(new float[]{0, 0, 1, 0, 0, 1, 1, 1}, three.get(2).toFloatArray(), 0, backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-rank-topk");
    }

    @Test void nativeHardmaxKeepsTheFirstTiedZeroAndAcceptsAnEmptyAxis() throws Exception {
        var source = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("n")));
        var shape = Shape.of(4);
        var tiny = Float.intBitsToFloat(1);
        var empty = HostValue.floats(Shape.of(0));
        check(source, List.of(ActivationOps.hardmax(source, -1)), 26,
                new Sample(HostValue.floats(shape, -0.0f, 0.0f, -1, -2), List.of(HostValue.floats(shape, 1, 0, 0, 0))),
                new Sample(HostValue.floats(shape, 0, tiny, -tiny, -0.0f), List.of(HostValue.floats(shape, 0, 1, 0, 0))),
                new Sample(empty, List.of(empty)));
        OnnxConformance.checkNativeExport(directory.resolve("ordering.onnx"), "native-hardmax");
    }

    @ParameterizedTest
    @EnumSource(names = {"UINT32", "UINT64", "FLOAT8E5M2", "FLOAT6E3M2"})
    void preservesEncodedOrderAndPayloadsWithRuntimeK(EncodedDataType type) throws Exception {
        var input = Tensor.input(new TensorDescriptor(type, Shape.ofDimensions(new DynamicDimension("n"))));
        var top = input.topK(3, -1);
        var k = RuntimeShapeOps.extent(input, 0).sub(ScalarValue.int64(1)).expandDims(0);
        var dynamic = RuntimeShapeOps.topK(input, k, 0, true, true);
        long max = type == EncodedDataType.UINT32 ? 0xffff_ffffL : -1L;
        long high = type == EncodedDataType.UINT32 ? 0x8000_0000L : Long.MIN_VALUE;
        var values = switch (type) {
            case UINT32, UINT64 -> new long[]{max, high, 0, high + 1, 1, max};
            case FLOAT8E5M2 -> new long[]{0, 0x80, 0x7d, 0x7e, 0xfc, 1};
            case FLOAT6E3M2 -> new long[]{0, 32, 30, 31, 63, 1};
            default -> throw new AssertionError(type);
        };
        long[] order = type.unsigned() ? new long[]{2, 4, 1, 3, 0, 5} : new long[]{4, 1, 0, 5, 2, 3};
        long[] largest = switch (type) {
            case UINT32, UINT64 -> new long[]{0, 5, 3, 1, 4};
            case FLOAT8E5M2 -> new long[]{2, 3, 5, 0, 1};
            case FLOAT6E3M2 -> new long[]{3, 2, 5, 0, 1};
            default -> throw new AssertionError(type);
        };
        long minimum = type == EncodedDataType.FLOAT8E5M2 ? 2 : order[0];
        long maximum = type.unsigned() ? 5 : 3;
        var first = encodedSample(type, values, order, largest, minimum, maximum);
        var second = encodedSample(type, Arrays.copyOf(values, 3),
                type.unsigned() ? new long[]{2, 1, 0} : new long[]{1, 0, 2},
                type.unsigned() ? new long[]{0, 1, 2} : new long[]{2, 0, 1},
                type.unsigned() || type == EncodedDataType.FLOAT8E5M2 ? 2 : 1, type.unsigned() ? 0 : 2);
        int opset = switch (type) {
            case UINT32 -> Onnx.OPSET;
            case UINT64 -> 18;
            case FLOAT8E5M2 -> 26;
            case FLOAT6E3M2 -> 28;
            default -> throw new AssertionError(type);
        };
        check(input, List.of(input.sort(0), input.argsort(0), top.values(), top.indices(),
                input.argMin(0), input.argMax(0, false, ArgExtremaTiePolicy.LAST_INDEX), dynamic.values(), dynamic.indices()),
                opset, first, second);
        OnnxConformance.checkNativeExport(directory.resolve("ordering.onnx"), "native-encoded-order-" + type.name().toLowerCase(Locale.ROOT));
    }

    private static Sample encodedSample(EncodedDataType type, long[] lanes, long[] order, long[] largest, long min, long max) {
        var top = Arrays.copyOf(largest, 3);
        var dynamic = Arrays.copyOf(largest, lanes.length - 1);
        return new Sample(encoded(type, lanes), List.of(encoded(type, lanes, order), HostValue.longs(Shape.of(order.length), order),
                encoded(type, lanes, top), HostValue.longs(Shape.of(3), top), HostValue.longs(Shape.scalar(), min),
                HostValue.longs(Shape.scalar(), max), encoded(type, lanes, dynamic), HostValue.longs(Shape.of(dynamic.length), dynamic)));
    }

    private static HostValue encoded(EncodedDataType type, long[] source, long[] positions) {
        var lanes = new long[positions.length];
        for (int i = 0; i < lanes.length; i++) lanes[i] = source[Math.toIntExact(positions[i])];
        return encoded(type, lanes);
    }

    private static HostValue encoded(EncodedDataType type, long[] lanes) {
        var bytes = ByteBuffer.allocate(lanes.length * (type.carrier().bitWidth() / Byte.SIZE)).order(ByteOrder.nativeOrder());
        for (long lane : lanes) {
            if (type.unsigned()) bytes.putLong(lane);
            else bytes.putInt(Math.toIntExact(lane));
        }
        return HostValue.copyOf(new TensorDescriptor(type, Shape.of(lanes.length)), bytes.array());
    }

    private record Sample(HostValue input, List<HostValue> outputs) {}

    private void check(Tensor input, List<Tensor> outputs, int opset, Sample... samples) throws Exception {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of("data"),
                IntStream.range(0, outputs.size()).mapToObj(i -> "out_" + i).toList());
        var saved = directory.resolve("ordering.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var file = directory.resolve("ordering.onnx");
        Onnx.write(file, nativeModel);
        assertEquals(opset, ModelProto.parseFrom(Files.readAllBytes(file)).getOpsetImport(0).getVersion());
        var imported = Onnx.read(file);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, imported)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(List.of(sample.input()));
                            assertEquals(sample.outputs().size(), actual.size(), provider);
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.outputs().get(i);
                                String location = provider + (model == nativeModel ? " native" : " ONNX") + " output " + i;
                                assertEquals(expected.descriptor(), actual.get(i).descriptor(), location);
                                assertArrayEquals(expected.data().toArray(ValueLayout.JAVA_BYTE),
                                        actual.get(i).data().toArray(ValueLayout.JAVA_BYTE), location);
                            }
                        }
                    }
                }
            }
        }
    }
}
