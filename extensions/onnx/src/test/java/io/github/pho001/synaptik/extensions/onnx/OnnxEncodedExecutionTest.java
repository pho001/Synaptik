package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.ops.QuantizationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.math.BigInteger;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.ints;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.run;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.writeModel;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxEncodedExecutionTest {
    @Test void wideUnsignedDivideRemainderAndConversionsUseAllBits(@TempDir Path dir) throws Exception {
        long[] x = {-1L, Long.MIN_VALUE, -1L, 5, 0, -1L, Long.MIN_VALUE + 5, 1L << 62};
        long[] y = {3, -1L, Long.MIN_VALUE, 2, 1, 1, Long.MIN_VALUE, 63};
        var shape = Shape.of(x.length);
        var type = OnnxTensor.UINT64.descriptor(shape);
        var graph = GraphProto.newBuilder().setName("unsigned_edges")
                .addInput(OnnxExport.valueInfo("x", type)).addInput(OnnxExport.valueInfo("y", type))
                .addNode(node("Div", "q", "x", "y"))
                .addNode(node("Mod", "r", "x", "y"))
                .addNode(node("Less", "lt", "x", "y"))
                .addNode(node("Cast", "dbl", "x").addAttribute(integer("to", OnnxTensor.FLOAT64.number)))
                .addNode(node("Cast", "single", "x").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("Cast", "low", "x").addAttribute(integer("to", OnnxTensor.UINT32.number)))
                .addNode(node("ReduceMax", "largest", "x").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceMean", "average", "x").addAttribute(integer("keepdims", 0)))
                .addOutput(OnnxExport.valueInfo("q", type)).addOutput(OnnxExport.valueInfo("r", type))
                .addOutput(OnnxExport.valueInfo("lt", OnnxTensor.BOOL.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("dbl", OnnxTensor.FLOAT64.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("single", OnnxTensor.FLOAT32.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("low", OnnxTensor.UINT32.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("largest", OnnxTensor.UINT64.descriptor(Shape.scalar())))
                .addOutput(OnnxExport.valueInfo("average", OnnxTensor.UINT64.descriptor(Shape.scalar())));
        run(dir, graph, 10, 21, List.of(HostValue.copyOf(type, MemorySegment.ofArray(x)), HostValue.copyOf(type, MemorySegment.ofArray(y))), out -> {
            assertEquals(type, out.getFirst().descriptor());
            long[] quotient = new long[x.length], remainder = new long[x.length], low = new long[x.length];
            byte[] less = new byte[x.length];
            double[] doubles = new double[x.length];
            float[] floats = new float[x.length];
            var total = BigInteger.ZERO;
            for (int i = 0; i < x.length; i++) {
                quotient[i] = Long.divideUnsigned(x[i], y[i]);
                remainder[i] = Long.remainderUnsigned(x[i], y[i]);
                less[i] = (byte) (Long.compareUnsigned(x[i], y[i]) < 0 ? 1 : 0);
                low[i] = Integer.toUnsignedLong((int) x[i]);
                var magnitude = new BigInteger(Long.toUnsignedString(x[i]));
                total = total.add(magnitude);
                doubles[i] = magnitude.doubleValue();
                floats[i] = magnitude.floatValue();
            }
            assertArrayEquals(quotient, out.get(0).toLongArray());
            assertArrayEquals(remainder, out.get(1).toLongArray());
            assertArrayEquals(less, out.get(2).toByteArray());
            assertArrayEquals(doubles, out.get(3).toDoubleArray());
            assertArrayEquals(floats, out.get(4).toFloatArray());
            assertArrayEquals(low, out.get(5).toLongArray());
            assertArrayEquals(new long[]{-1L}, out.get(6).toLongArray());
            assertArrayEquals(new long[]{total.divide(BigInteger.valueOf(x.length)).longValue()}, out.getLast().toLongArray());
        });
    }

    @Test void nativeUnsignedContractionSignAndComplementPreserveHighBits(@TempDir Path dir) throws Exception {
        var tensorInputs = new ArrayList<Tensor>();
        var tensorOutputs = new ArrayList<Tensor>();
        var inputs = new ArrayList<HostValue>();
        var inNames = new ArrayList<String>();
        var outNames = new ArrayList<String>();
        var expected = new ArrayList<long[]>();
        var wire = GraphProto.newBuilder().setName("unsigned_native_composition");
        for (var format : List.of(OnnxTensor.UINT32, OnnxTensor.UINT64)) {
            int bits = format == OnnxTensor.UINT32 ? 32 : 64;
            long high = 1L << (bits - 1), max = (high << 1) - 1;
            var a = Tensor.input(format.descriptor(Shape.of(2, 3)));
            var b = Tensor.input(format.descriptor(Shape.of(3)));
            tensorInputs.add(a);
            tensorInputs.add(b);
            inNames.addAll(List.of("a" + bits, "b" + bits));
            long[] payload = {max, 0, 1, high, 2, 0};
            inputs.add(HostValue.copyOf(a.descriptor(), MemorySegment.ofArray(payload)));
            inputs.add(HostValue.copyOf(b.descriptor(), MemorySegment.ofArray(new long[]{3, 5, 1})));
            var dot = EncodedOps.unsignedMatMul(a, b);
            var not = EncodedOps.unsignedNot(a);
            var sign = EncodedOps.unsignedSign(a);
            tensorOutputs.addAll(List.of(dot, not, sign));
            outNames.addAll(List.of("dot" + bits, "not" + bits, "sign" + bits));
            expected.add(new long[]{max - 1, high + 10});
            expected.add(new long[]{0, max, max - 1, high - 1, max - 2, max});
            expected.add(new long[]{1, 0, 1, 1, 1, 0});
            wire.addInput(OnnxExport.valueInfo("a" + bits, a.descriptor()))
                    .addInput(OnnxExport.valueInfo("b" + bits, b.descriptor()))
                    .addNode(node("MatMul", "dot" + bits, "a" + bits, "b" + bits))
                    .addNode(node("BitwiseNot", "not" + bits, "a" + bits))
                    .addNode(node("Sign", "sign" + bits, "a" + bits))
                    .addOutput(OnnxExport.valueInfo("dot" + bits, dot.descriptor()))
                    .addOutput(OnnxExport.valueInfo("not" + bits, not.descriptor()))
                    .addOutput(OnnxExport.valueInfo("sign" + bits, sign.descriptor()));
        }
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(tensorOutputs).withInputs(tensorInputs), state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(inNames, outNames);
        var saved = dir.resolve("unsigned.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var export = dir.resolve("native-unsigned.onnx");
        Onnx.write(export, nativeModel);
        var reimported = Onnx.read(export);
        var original = Onnx.read(writeModel(dir, wire, 10, 21));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, reimported, original))
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var outputs = session.run(inputs);
                    for (int i = 0; i < outputs.size(); i++) {
                        assertEquals(tensorOutputs.get(i).descriptor(), outputs.get(i).descriptor());
                        assertArrayEquals(expected.get(i), outputs.get(i).toLongArray(), backend + " " + outNames.get(i));
                    }
                }
        }
        OnnxConformance.checkNativeExport(export, "native-unsigned-contraction");
    }

    @Test void nativeUnsignedMeansPreserveHighBitsWithFixedSignedAndEmptyRuntimeAxes(@TempDir Path dir) throws Exception {
        var matrix = Shape.of(2, 2);
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("axes_count")));
        var inputs = new ArrayList<Tensor>();
        var outputs = new ArrayList<Tensor>();
        var inputNames = new ArrayList<String>();
        var names = new ArrayList<String>();
        var samples = new ArrayList<HostValue>();
        var wire = GraphProto.newBuilder().setName("wide_means");
        for (var format : List.of(OnnxTensor.UINT32, OnnxTensor.UINT64)) {
            String bits = format == OnnxTensor.UINT32 ? "32" : "64";
            long maximum = format == OnnxTensor.UINT32 ? 0xffff_ffffL : -1L;
            var data = Tensor.input(format.descriptor(matrix));
            inputs.add(data);
            inputNames.add("a" + bits);
            samples.add(HostValue.copyOf(data.descriptor(), MemorySegment.ofArray(new long[]{maximum, maximum - 2, 0, 4})));
            wire.addInput(OnnxExport.valueInfo("a" + bits, data.descriptor()));
            var results = List.of(data.mean(-1), RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.MEAN, true, false),
                    RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.MEAN, true, true));
            var label = List.of("fixed" + bits, "mean" + bits, "noop" + bits);
            outputs.addAll(results);
            names.addAll(label);
            for (int i = 0; i < results.size(); i++) {
                wire.addNode(node("ReduceMean", label.get(i), "a" + bits, i == 0 ? "fixed_axes" : "axes")
                        .addAttribute(OnnxExport.integer("keepdims", i == 0 ? 0 : 1))
                        .addAttribute(OnnxExport.integer("noop_with_empty_axes", i == 2 ? 1 : 0)));
                wire.addOutput(OnnxExport.valueInfo(label.get(i), results.get(i).descriptor()));
            }
        }
        inputs.add(axes);
        inputNames.add("axes");
        wire.addInput(OnnxExport.valueInfo("axes", axes.descriptor()))
                .addInitializer(tensor("fixed_axes", OnnxTensor.INT64, Shape.of(1)).addInt64Data(-1));
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), state, Map.of(), Map.of());
        var saved = dir.resolve("unsigned-mean.synmodel");
        Artifacts.save(saved, new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(inputNames, names),
                StateSnapshot.of(state, Map.of())));
        var nativeModel = Artifacts.loadCurrent(saved);
        var export = dir.resolve("unsigned-mean.onnx");
        Onnx.write(export, nativeModel);
        var reimported = Onnx.read(export);
        var original = Onnx.read(writeModel(dir, wire, 10, 21));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, reimported, original))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    for (int axis : new int[]{-1, 0, 2}) {
                        var feed = new ArrayList<>(samples);
                        feed.add(axis == 2 ? HostValue.longs(Shape.of(0)) : HostValue.longs(Shape.of(1), axis));
                        var result = session.run(feed);
                        for (int i = 0; i < samples.size(); i++) {
                            long high = i == 0 ? 1L << 31 : Long.MIN_VALUE;
                            long maximum = i == 0 ? 0xffff_ffffL : -1L;
                            long[] rows = {maximum - 1, 2};
                            assertArrayEquals(rows, result.get(3 * i).toLongArray(), backend);
                            long[] reduced = axis == -1 ? rows : axis == 0 ? new long[]{high - 1, high} : new long[]{high};
                            assertArrayEquals(reduced, result.get(3 * i + 1).toLongArray(), backend);
                            assertArrayEquals(axis == 2 ? samples.get(i).toLongArray() : reduced, result.get(3 * i + 2).toLongArray(), backend);
                            assertEquals(axis == -1 ? Shape.of(2, 1) : axis == 0 ? Shape.of(1, 2) : Shape.of(1, 1),
                                    result.get(3 * i + 1).descriptor().shape(), backend);
                        }
                    }
                    var invalid = new ArrayList<>(samples);
                    invalid.add(HostValue.longs(Shape.of(2), 0, -2));
                    assertThrows(IllegalArgumentException.class, () -> session.run(invalid), backend);
                    invalid.set(2, HostValue.longs(Shape.of(1), -3));
                    assertThrows(IllegalArgumentException.class, () -> session.run(invalid), backend);
                }
        }
        OnnxConformance.checkNativeExport(export, "native-unsigned-mean");
    }

    @Test void exportsNativeMixedByteAndFp8QuantizedContraction(@TempDir Path dir) throws Exception {
        var aShape = Shape.of(1, 2);
        var bShape = Shape.of(2, 2);
        var scalar = Shape.scalar();
        var a = Tensor.input(OnnxTensor.UINT8.descriptor(aShape));
        var aScale = Tensor.input(DataType.FLOAT32, scalar);
        var aZero = Tensor.input(OnnxTensor.UINT8.descriptor(scalar));
        var b = Tensor.input(OnnxTensor.FLOAT8E4M3FN.descriptor(bShape));
        var bScale = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var bZero = Tensor.input(OnnxTensor.FLOAT8E4M3FN.descriptor(Shape.of(2)));
        var scale = Tensor.input(DataType.FLOAT32, scalar);
        var zero = Tensor.input(OnnxTensor.FLOAT8E5M2.descriptor(scalar));
        var product = QuantizationOps.qLinearLowFloatMatMul(a, aScale, aZero, b, bScale, bZero, scale, zero);
        var restored = QuantizationOps.dequantizeLowFloat(product, scale, zero, 1, 0, DataType.FLOAT32);
        var requantized = QuantizationOps.quantizeLowFloat(restored, scale, zero,
                zero.descriptor().encodedDataType().orElseThrow(), 1, 0, null, true);
        var arguments = List.of(a, aScale, aZero, b, bScale, bZero, scale, zero);
        var names = List.of("a", "a_scale", "a_zero", "b", "b_scale", "b_zero", "scale", "zero");
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(product, restored, requantized)).withInputs(arguments),
                state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(
                names, List.of("product", "restored", "requantized"));
        var saved = dir.resolve("mixed-quantized.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var model = Artifacts.loadCurrent(saved);
        var wire = dir.resolve("mixed-quantized.onnx");
        Onnx.write(wire, model);
        var reimported = Onnx.read(wire);
        var source = GraphProto.newBuilder().setName("explicit_fp8_zero_point");
        for (int i = 0; i < arguments.size(); i++) source.addInput(OnnxExport.valueInfo(names.get(i), arguments.get(i).descriptor()));
        var original = Onnx.read(writeModel(dir, source
                .addNode(node("QLinearMatMul", "product", names.toArray(String[]::new)))
                .addNode(node("DequantizeLinear", "restored", "product", "scale", "zero"))
                .addNode(node("QuantizeLinear", "requantized", "restored", "scale", "zero"))
                .addOutput(OnnxExport.valueInfo("product", product.descriptor()))
                .addOutput(OnnxExport.valueInfo("restored", restored.descriptor()))
                .addOutput(OnnxExport.valueInfo("requantized", requantized.descriptor())), 10, 21));
        var argumentsAtPoint = List.of(
                HostValue.copyOf(a.descriptor(), MemorySegment.ofArray(new int[]{3, 5})),
                HostValue.floats(scalar, .5f), HostValue.copyOf(aZero.descriptor(), MemorySegment.ofArray(new int[]{1})),
                HostValue.copyOf(b.descriptor(), MemorySegment.ofArray(new int[]{0x38, 0x40, 0xb8, 0x30})),
                HostValue.floats(Shape.of(2), 2, .5f),
                HostValue.copyOf(bZero.descriptor(), MemorySegment.ofArray(new int[]{0, 0x30})),
                HostValue.floats(scalar, .5f), HostValue.copyOf(zero.descriptor(), MemorySegment.ofArray(new int[]{0x38})));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(model, reimported, original)) try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                var result = session.run(argumentsAtPoint);
                assertEquals(product.descriptor(), result.getFirst().descriptor(), backend);
                assertArrayEquals(new int[]{0xc3, 0x40}, result.getFirst().toIntArray(), backend);
                assertArrayEquals(new float[]{-2, .75f}, result.get(1).toFloatArray(), backend);
                assertArrayEquals(new int[]{0xc3, 0x40}, result.getLast().toIntArray(), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-mixed-quantized-contraction");
    }

    @Test void quantizedMatrixChecksActualParameterShapesAcrossStandardRoundTrip(@TempDir Path dir) throws Exception {
        var matrix = Shape.of(2, 2);
        var two = Shape.of(2);
        var a = Tensor.input(OnnxTensor.UINT8.descriptor(matrix));
        var aScale = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("AS")));
        var aZero = Tensor.input(OnnxTensor.UINT8.descriptor(
                Shape.ofDimensions(new DynamicDimension("AZR"), new DynamicDimension("AZC"))));
        var b = Tensor.input(OnnxTensor.INT8.descriptor(matrix));
        var bScale = Tensor.input(DataType.FLOAT32, two);
        var bZero = Tensor.input(OnnxTensor.INT8.descriptor(two));
        var scale = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("YS")));
        var zero = Tensor.input(OnnxTensor.UINT8.descriptor(Shape.ofDimensions(new DynamicDimension("YZ"))));
        var product = QuantizationOps.qLinearMatMul(a, aScale, aZero, b, bScale, bZero, scale, zero);
        var arguments = List.of(a, aScale, aZero, b, bScale, bZero, scale, zero);
        var names = List.of("a", "a_scale", "a_zero", "b", "b_scale", "b_zero", "scale", "zero");
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(product)).withInputs(arguments), state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(names, List.of("product"));
        var saved = dir.resolve("checked-matmul.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(saved);
        var wire = dir.resolve("checked-matmul.onnx");
        Onnx.write(wire, cold);
        var reimported = Onnx.read(wire);
        var source = GraphProto.newBuilder().setName("symbolic_matrix_quantization");
        for (int i = 0; i < arguments.size(); i++) source.addInput(OnnxExport.valueInfo(names.get(i), arguments.get(i).descriptor()));
        var original = Onnx.read(writeModel(dir, source.addNode(node("QLinearMatMul", "product", names.toArray(String[]::new)))
                .addOutput(OnnxExport.valueInfo("product", product.descriptor())), 10, 10));
        var args = List.of(byteLanes(OnnxTensor.UINT8, matrix, 6, 2, 1, 9),
                HostValue.floats(Shape.of(2, 1), .5f, .25f), byteLanes(OnnxTensor.UINT8, Shape.of(2, 1), 4, 3),
                byteLanes(OnnxTensor.INT8, matrix, 1, 3, 2, -4), HostValue.floats(two, .5f, 1),
                byteLanes(OnnxTensor.INT8, two, 0, 1), HostValue.floats(Shape.of(1), .5f),
                byteLanes(OnnxTensor.UINT8, Shape.of(1), 20));
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu))) {
            for (var model : List.of(cold, reimported, original)) {
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    var bad = new ArrayList<>(args);
                    bad.set(2, byteLanes(OnnxTensor.UINT8, Shape.of(1, 1), 4));
                    assertThrows(IllegalArgumentException.class, () -> session.run(bad), cpu);
                    bad.set(2, byteLanes(OnnxTensor.UINT8, matrix, 4, 4, 3, 3));
                    bad.set(1, HostValue.floats(matrix, .5f, .5f, .25f, .25f));
                    assertThrows(IllegalArgumentException.class, () -> session.run(bad), cpu);
                    var actual = session.run(args).getFirst();
                    assertEquals(OnnxTensor.UINT8.descriptor(matrix), actual.descriptor(), cpu);
                    assertArrayEquals(new int[]{19, 34, 22, 3}, actual.toIntArray(), cpu);
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-matmul-quantization");
    }

    private static HostValue byteLanes(OnnxTensor type, Shape shape, int... lanes) {
        return HostValue.copyOf(type.descriptor(shape), MemorySegment.ofArray(lanes));
    }

    @Test void blockedFp6UsesExactMxScaleAndRetainsCodesAfterExport(@TempDir Path dir) throws Exception {
        var shape = Shape.of(5);
        var format = OnnxTensor.FLOAT6E3M2;
        var graph = GraphProto.newBuilder().setName("blocked_mx")
                .addInput(OnnxExport.valueInfo("x", OnnxTensor.FLOAT32.descriptor(shape)))
                .addInitializer(tensor("scale", OnnxTensor.FLOAT8E8M0, Shape.of(3)).addAllInt32Data(List.of(126, 127, 128)))
                .addNode(node("QuantizeLinear", "codes", "x", "scale").addAttribute(integer("axis", 0))
                        .addAttribute(integer("block_size", 2)).addAttribute(integer("output_dtype", format.number)))
                .addNode(node("DequantizeLinear", "y", "codes", "scale").addAttribute(integer("axis", 0))
                        .addAttribute(integer("block_size", 2)).addAttribute(integer("output_dtype", OnnxTensor.FLOAT32.number)))
                .addOutput(OnnxExport.valueInfo("codes", format.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("y", OnnxTensor.FLOAT32.descriptor(shape)));
        float[] values = {.5f, -1, .25f, 5, 28};
        run(dir, graph, 14, 28, List.of(HostValue.floats(shape, values)), out -> {
            assertEquals(format.descriptor(shape), out.getFirst().descriptor());
            assertArrayEquals(new int[]{12, 48, 4, 21, 27}, out.getFirst().toIntArray());
            assertArrayEquals(values, out.getLast().toFloatArray());
        });
    }

    @Test void exportsNativeBlockedFp6WithMxScaleAndNonzeroOffsets(@TempDir Path dir) throws Exception {
        var shape = Shape.of(5);
        var blocks = Shape.of(3);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var scale = Tensor.input(new TensorDescriptor(EncodedDataType.FLOAT8E8M0, blocks));
        var e2m3 = Tensor.input(new TensorDescriptor(EncodedDataType.FLOAT6E2M3, blocks));
        var e3m2 = Tensor.input(new TensorDescriptor(EncodedDataType.FLOAT6E3M2, blocks));
        var formals = List.of(data, scale, e2m3, e3m2);
        var results = new ArrayList<Tensor>(4);
        for (var offset : List.of(e2m3, e3m2)) {
            var quantized = QuantizationOps.quantizeLowFloat(data, scale, offset,
                    offset.descriptor().encodedDataType().orElseThrow(), -1, 2, null, true);
            results.add(quantized);
            results.add(QuantizationOps.dequantizeLowFloat(quantized, scale, offset, -1, 2, null));
        }
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(results).withInputs(formals), state, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "scale", "e2m3_zero", "e3m2_zero"),
                        List.of("e2m3_quantized", "e2m3_restored", "e3m2_quantized", "e3m2_restored")),
                StateSnapshot.of(state, Map.of()));
        var saved = dir.resolve("blocked-fp6.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.load(saved);
        var wire = dir.resolve("blocked-fp6.onnx");
        Onnx.write(wire, cold);
        var reimported = Onnx.read(wire);
        var operands = List.of(HostValue.floats(shape, .8125f, -1.625f, 2.25f, -6.5f, 19),
                HostValue.copyOf(scale.descriptor(), MemorySegment.ofArray(new int[]{126, 128, 126})),
                HostValue.copyOf(e2m3.descriptor(), MemorySegment.ofArray(new int[]{2, 36, 8})),
                HostValue.copyOf(e3m2.descriptor(), MemorySegment.ofArray(new int[]{4, 40, 12})));
        var descriptors = results.stream().map(Tensor::descriptor).toList();
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(cold, reimported)) try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                var out = session.run(operands);
                assertEquals(descriptors, out.stream().map(HostValue::descriptor).toList(), backend);
                assertArrayEquals(new int[]{15, 52, 5, 55, 31}, out.get(0).toIntArray(), backend);
                assertArrayEquals(new float[]{.8125f, -1.625f, 2.25f, -6.5f, 3.25f}, out.get(1).toFloatArray(), backend);
                assertArrayEquals(new int[]{16, 50, 9, 52, 31}, out.get(2).toIntArray(), backend);
                assertArrayEquals(new float[]{.875f, -1.625f, 2.25f, -7, 13.5f}, out.get(3).toFloatArray(), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-fp6-mx-quantization");
    }

    @Test void nativeBlockedQuantizationChecksIndependentActualParameterShapes(@TempDir Path dir) throws Exception {
        var data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("time")));
        var scale = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("scale_rows"), new DynamicDimension("blocks")));
        var zero = Tensor.input(OnnxTensor.INT8.descriptor(
                Shape.ofDimensions(new DynamicDimension("zero_rows"), new DynamicDimension("zero_blocks"))));
        var quantized = QuantizationOps.quantizeLinear(data, scale, zero, zero.descriptor().narrowInteger().orElseThrow(), -1, 2, null);
        var restored = QuantizationOps.dequantizeLinear(quantized, scale, zero, -1, 2, null);
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(quantized, restored)).withInputs(List.of(data, scale, zero)),
                state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "scale", "zero"), List.of("quantized", "restored"));
        var artifact = dir.resolve("symbolic-blocked-quantization.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(artifact);
        var wire = dir.resolve("symbolic-blocked-quantization.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var source = HostValue.floats(Shape.of(2, 3), 1, 5, 6, -3, 2, 3);
        var scales = HostValue.floats(Shape.of(2, 2), 2, 3, 1, 4);
        var zeros = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(2, 2)), MemorySegment.ofArray(new int[]{1, -2, 0, 3}));
        var wrongZeros = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(1, 2)), MemorySegment.ofArray(new int[]{1, -2}));
        var empty = HostValue.floats(Shape.of(2, 0));
        var emptyZero = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(2, 0)), MemorySegment.ofArray(new int[0]));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var outputs = session.run(List.of(source, scales, zeros));
                assertArrayEquals(new int[]{1, 3, 0, -3, 2, 4}, outputs.getFirst().toIntArray(), provider);
                assertArrayEquals(new float[]{0, 4, 6, -3, 2, 4}, outputs.getLast().toFloatArray(), provider);
                for (var result : session.run(List.of(empty, empty, emptyZero)))
                    assertEquals(Shape.of(2, 0), result.descriptor().shape(), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(source, HostValue.floats(Shape.of(1, 2), 2, 3), wrongZeros)), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(source, scales, wrongZeros)), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(empty, HostValue.floats(Shape.of(1, 0)), emptyZero)), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-blocked-quantization");
    }

    @Test void nativeAxialQuantizationPreservesSingletonsWithoutBroadcastingAnOffsetMismatch(@TempDir Path dir) throws Exception {
        var data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("time")));
        var scale = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("scales")));
        var zero = Tensor.input(OnnxTensor.INT8.descriptor(Shape.ofDimensions(new DynamicDimension("zeros"))));
        var q = QuantizationOps.quantizeLinear(data, scale, zero, zero.descriptor().narrowInteger().orElseThrow(), -1, 0, null);
        var dq = QuantizationOps.dequantizeLinear(q, scale, zero, -1, 0, null);
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(q, dq)).withInputs(List.of(data, scale, zero)),
                state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "scale", "zero"), List.of("quantized", "restored"));
        var artifact = dir.resolve("symbolic-axial-quantization.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(artifact);
        var wire = dir.resolve("symbolic-axial-quantization.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var source = HostValue.floats(Shape.of(2, 3), 1, 5, 6, -3, 2, 3);
        var steps = HostValue.floats(Shape.of(3), 2, 3, 1);
        var offset = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(3)), MemorySegment.ofArray(new int[]{1, -2, 0}));
        var oneStep = HostValue.floats(Shape.of(1), 2);
        var oneOffset = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(1)), MemorySegment.ofArray(new int[]{1}));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var axial = session.run(List.of(source, steps, offset));
                assertArrayEquals(new int[]{1, 0, 6, -1, -1, 3}, axial.getFirst().toIntArray(), provider);
                assertArrayEquals(new float[]{0, 6, 6, -4, 3, 3}, axial.getLast().toFloatArray(), provider);
                var scalar = session.run(List.of(source, oneStep, oneOffset));
                assertArrayEquals(new int[]{1, 3, 4, -1, 2, 3}, scalar.getFirst().toIntArray(), provider);
                assertArrayEquals(new float[]{0, 4, 6, -4, 2, 4}, scalar.getLast().toFloatArray(), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(source, steps, oneOffset)), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(source, oneStep, offset)), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(HostValue.floats(Shape.of(2, 1), 2, 4), steps, offset)), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-axial-quantization");
    }

    @Test void nativeScalarQuantizationChecksSingletonsWithoutUsingAnIrrelevantAxis(@TempDir Path dir) throws Exception {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var scale = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var steps = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("steps")));
        var zero = Tensor.input(OnnxTensor.INT8.descriptor(Shape.ofDimensions(new DynamicDimension("zeros"))));
        var format = zero.descriptor().narrowInteger().orElseThrow();
        var q1 = QuantizationOps.quantizeLinear(data, scale, zero, format, 7, 0, null);
        var q2 = QuantizationOps.quantizeLinear(data, steps, zero, format, 7, 0, null);
        var outputs = List.of(q1, QuantizationOps.dequantizeLinear(q1, scale, zero, 7, 0, null),
                q2, QuantizationOps.dequantizeLinear(q2, steps, zero, 7, 0, null));
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(data, scale, steps, zero)),
                state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(
                List.of("data", "scale", "steps", "zero"), List.of("scalar_q", "scalar_y", "vector_q", "vector_y"));
        var artifact = dir.resolve("runtime-singletons.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(artifact);
        var wire = dir.resolve("runtime-singletons.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var source = HostValue.floats(Shape.of(3), 2, 5, -9);
        var scalar = HostValue.floats(Shape.scalar(), 2);
        var vector = HostValue.floats(Shape.of(1), 4);
        var offset = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(1)), MemorySegment.ofArray(new int[]{3}));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var results = session.run(List.of(source, scalar, vector, offset));
                assertArrayEquals(new int[]{4, 5, -1}, results.get(0).toIntArray(), provider);
                assertArrayEquals(new float[]{2, 4, -8}, results.get(1).toFloatArray(), provider);
                assertArrayEquals(new int[]{3, 4, 1}, results.get(2).toIntArray(), provider);
                assertArrayEquals(new float[]{0, 4, -8}, results.get(3).toFloatArray(), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(source, scalar, source, offset)), provider);
                var wrong = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(3)), MemorySegment.ofArray(new int[]{3, 3, 3}));
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(source, scalar, vector, wrong)), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-quantization-runtime-singletons");
    }

    @Test void nativeAxialQuantizationUsesTheActualDataRankAndSignedAxis(@TempDir Path dir) throws Exception {
        var sourceShape = Shape.ofDimensions(new DynamicDimension("lanes"));
        var source = Tensor.input(DataType.FLOAT32, sourceShape);
        var layout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var scale = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("scales")));
        var zero = Tensor.input(OnnxTensor.INT8.descriptor(Shape.ofDimensions(new DynamicDimension("zeros"))));
        var data = RuntimeShapeOps.reshape(source, layout, true);
        var q = QuantizationOps.quantizeLinear(data, scale, zero, zero.descriptor().narrowInteger().orElseThrow(), -1, 0, null);
        var dq = QuantizationOps.dequantizeLinear(q, scale, zero, -1, 0, null);
        var originalSize = RuntimeShapeOps.shape(source);
        var outputs = List.of(RuntimeShapeOps.reshape(q, originalSize, true, sourceShape),
                RuntimeShapeOps.reshape(dq, originalSize, true, sourceShape));
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(source, layout, scale, zero)),
                state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("source", "layout", "scale", "zero"), List.of("quantized", "restored"));
        var artifact = dir.resolve("runtime-rank-quantization.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(artifact);
        var wire = dir.resolve("runtime-rank-quantization.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var data6 = HostValue.floats(Shape.of(6), 1, 5, 6, -3, 2, 3);
        var scale3 = HostValue.floats(Shape.of(3), 2, 3, 1);
        var zero3 = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(3)), MemorySegment.ofArray(new int[]{1, -2, 0}));
        var scale2 = HostValue.floats(Shape.of(2), 2, 1);
        var zero2 = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(2)), MemorySegment.ofArray(new int[]{1, 0}));
        var scalarInput = HostValue.floats(Shape.of(1), 5);
        var scalarLayout = HostValue.longs(Shape.of(0));
        var scalarScale = HostValue.floats(Shape.of(1), 2);
        var scalarOffset = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(1)), MemorySegment.ofArray(new int[]{1}));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var first = session.run(List.of(data6, HostValue.longs(Shape.of(2), 2, 3), scale3, zero3));
                assertArrayEquals(new int[]{1, 0, 6, -1, -1, 3}, first.getFirst().toIntArray(), provider);
                assertArrayEquals(new float[]{0, 6, 6, -4, 3, 3}, first.getLast().toFloatArray(), provider);
                var second = session.run(List.of(data6, HostValue.longs(Shape.of(2), 3, 2), scale2, zero2));
                assertArrayEquals(new int[]{1, 5, 4, -3, 2, 3}, second.getFirst().toIntArray(), provider);
                assertArrayEquals(new float[]{0, 5, 6, -3, 2, 3}, second.getLast().toFloatArray(), provider);
                var scalar = session.run(List.of(scalarInput, scalarLayout, scalarScale, scalarOffset));
                assertArrayEquals(new int[]{3}, scalar.getFirst().toIntArray(), provider);
                assertArrayEquals(new float[]{4}, scalar.getLast().toFloatArray(), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(data6, HostValue.longs(Shape.of(1), 6), scale3, zero3)), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(scalarInput, scalarLayout, scale3, zero3)), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-rank-quantization");
    }

    @Test void nativeBlockedQuantizationChecksRuntimeRankAgainstScaleRank(@TempDir Path dir) throws Exception {
        var sourceShape = Shape.ofDimensions(new DynamicDimension("lanes"));
        var source = Tensor.input(DataType.FLOAT32, sourceShape);
        var layout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var scale = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("blocks")));
        var zero = Tensor.input(OnnxTensor.INT8.descriptor(scale.descriptor().shape()));
        var data = RuntimeShapeOps.reshape(source, layout, true);
        var q = QuantizationOps.quantizeLinear(data, scale, zero, zero.descriptor().narrowInteger().orElseThrow(), -1, 2, null);
        var dq = QuantizationOps.dequantizeLinear(q, scale, zero, -1, 2, null);
        var originalSize = RuntimeShapeOps.shape(source);
        var outputs = List.of(RuntimeShapeOps.reshape(q, originalSize, true, sourceShape),
                RuntimeShapeOps.reshape(dq, originalSize, true, sourceShape));
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(source, layout, scale, zero)),
                state, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("source", "layout", "scale", "zero"), List.of("quantized", "restored"));
        var artifact = dir.resolve("runtime-rank-blocked.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(state, Map.of())));
        var cold = Artifacts.loadCurrent(artifact);
        var wire = dir.resolve("runtime-rank-blocked.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var data6 = HostValue.floats(Shape.of(6), 1, 5, 6, -3, 2, 3);
        var steps = HostValue.floats(Shape.of(2, 2), 2, 3, 1, 4);
        var offsets = HostValue.copyOf(OnnxTensor.INT8.descriptor(Shape.of(2, 2)), MemorySegment.ofArray(new int[]{1, -2, 0, 3}));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var actual = session.run(List.of(data6, HostValue.longs(Shape.of(2), 2, 3), steps, offsets));
                assertArrayEquals(new int[]{1, 3, 0, -3, 2, 4}, actual.getFirst().toIntArray(), provider);
                assertArrayEquals(new float[]{0, 4, 6, -3, 2, 4}, actual.getLast().toFloatArray(), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(data6, HostValue.longs(Shape.of(3), 1, 2, 3), steps, offsets)), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-rank-blocked-quantization");
    }

    @Test void blockedFp6DequantizationSubtractsExplicitZeroPoints(@TempDir Path dir) throws Exception {
        var shape = Shape.of(5, 2);
        var parameterShape = Shape.of(3, 2);
        var scaleType = OnnxTensor.FLOAT32.descriptor(parameterShape);
        var outputType = OnnxTensor.FLOAT32.descriptor(shape);
        var scale = HostValue.floats(parameterShape, 2, .5f, .25f, 4, .5f, 2);
        for (var format : List.of(OnnxTensor.FLOAT6E2M3, OnnxTensor.FLOAT6E3M2)) {
            boolean e2m3 = format == OnnxTensor.FLOAT6E2M3;
            // x = [[1,-2],[-.5,3.5],[2,-1.5],[5,0],[-7,.25]]; zero = [[.5,-1],[-2,1],[-4,.5]].
            int[] codes = e2m3 ? new int[]{8, 48, 36, 22, 16, 44, 26, 0, 62, 2}
                    : new int[]{12, 48, 40, 19, 16, 46, 21, 0, 55, 4};
            var zeros = e2m3 ? List.of(4, 40, 48, 8, 56, 4) : List.of(8, 44, 48, 12, 52, 8);
            var inputType = format.descriptor(shape);
            var graph = GraphProto.newBuilder().setName("blocked_fp6_dequantize")
                    .addInput(OnnxExport.valueInfo("x", inputType))
                    .addInput(OnnxExport.valueInfo("scale", scaleType))
                    .addInitializer(tensor("zero", format, parameterShape).addAllInt32Data(zeros))
                    .addNode(node("DequantizeLinear", "y", "x", "scale", "zero")
                            .addAttribute(integer("axis", -2)).addAttribute(integer("block_size", 2)))
                    .addOutput(OnnxExport.valueInfo("y", outputType));
            var inputs = List.of(HostValue.copyOf(inputType, MemorySegment.ofArray(codes)), scale);
            run(Files.createDirectory(dir.resolve(format.name())), graph, 14, 28, inputs, out -> {
                assertEquals(outputType, out.getFirst().descriptor());
                assertArrayEquals(new float[]{1, -.5f, -2, 2.25f, 1, -10, 1.75f, -4, -1.5f, -.5f},
                        out.getFirst().toFloatArray());
            });
        }
    }

    @Test void qLinearMatMulAcceptsFp8WithIntegerWeights(@TempDir Path dir) throws Exception {
        var format = OnnxTensor.FLOAT8E4M3FN;
        var x = format.descriptor(Shape.of(1, 2));
        var graph = GraphProto.newBuilder().setName("mixed_fp8_matmul")
                .addInput(OnnxExport.valueInfo("x", x))
                .addInitializer(tensor("w", OnnxTensor.INT8, Shape.of(2, 1)).addAllInt32Data(List.of(3, 4)))
                .addInitializer(tensor("scale", OnnxTensor.FLOAT32, Shape.scalar()).addFloatData(1))
                .addInitializer(tensor("fz", format, Shape.scalar()).addInt32Data(0))
                .addInitializer(tensor("iz", OnnxTensor.INT8, Shape.scalar()).addInt32Data(0))
                .addNode(node("QLinearMatMul", "y", "x", "scale", "fz", "w", "scale", "iz", "scale", "fz"))
                .addOutput(OnnxExport.valueInfo("y", format.descriptor(Shape.of(1, 1))));
        run(dir, graph, 10, 21, List.of(HostValue.copyOf(x, MemorySegment.ofArray(new int[]{56, 64}))), out -> {
            assertEquals(format.descriptor(Shape.of(1, 1)), out.getFirst().descriptor());
            assertArrayEquals(new int[]{83}, out.getFirst().toIntArray());
        });
    }

    @Test void qLinearMatMulE4M3FnByInt8KeepsE5M2BitsAcrossRoundTrips(@TempDir Path dir) throws Exception {
        var aFormat = OnnxTensor.FLOAT8E4M3FN;
        var yFormat = OnnxTensor.FLOAT8E5M2;
        var row = Shape.of(1, 2);
        var scalar = Shape.scalar();
        var output = yFormat.descriptor(row);
        var graph = GraphProto.newBuilder().setName("q1_mixed_float8_matmul")
                .addInput(OnnxExport.valueInfo("a", aFormat.descriptor(row)))
                .addInitializer(ints("az", aFormat, scalar, 0x30)) // 1/2
                .addInitializer(ints("b", OnnxTensor.INT8, Shape.of(2, 2), 3, 3, 5, 4))
                .addInitializer(ints("bz", OnnxTensor.INT8, scalar, 1))
                .addInitializer(ints("yz", yFormat, scalar, 0x32)) // 3/16
                .addInitializer(matmulScale("unit", OnnxTensor.FLOAT32, scalar, 1))
                .addNode(node("QLinearMatMul", "y", "a", "unit", "az", "b", "unit", "bz", "unit", "yz"))
                .addOutput(OnnxExport.valueInfo("y", output));
        var source = writeModel(dir, graph, 10, 21);
        // The checker validates both files without invoking the pinned INT32 reference evaluator.
        OnnxConformance.checkPortableRoundTrip(source, source);
        var saved = dir.resolve("q1-mixed-float8-matmul.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var cold = Artifacts.loadCurrent(saved);
        var wire = dir.resolve("q1-mixed-float8-matmul.onnx");
        Onnx.write(wire, cold);
        OnnxConformance.checkPortableRoundTrip(source, wire);
        var reimported = Onnx.read(wire);

        var inputs = List.of(byteLanes(aFormat, row, 0x3c, 0x28)); // [3/2, 1/4]
        // Centering gives [1,-1/4] @ [[2,2],[4,3]] = [1,5/4]. Unit scales and
        // the output zero point give [19/16,23/16], nearest to E5M2 [5/4,3/2].
        int[] expectedCodes = {0x3d, 0x3e};
        var variants = List.of(Map.entry(saved, cold), Map.entry(wire, reimported));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var variant : variants) try (var session = Execution.on(runtime).load(variant.getValue()).compileInference()) {
                var result = session.run(inputs).getFirst();
                var label = backend + " " + variant.getKey().getFileName();
                assertEquals(output, result.descriptor(), label);
                assertArrayEquals(expectedCodes, result.toIntArray(), label);
            }
        }
    }

    @Test void qLinearMatMulFp8PairsUseRowColumnAndOutputZeroPoints(@TempDir Path dir) throws Exception {
        var left = Shape.of(2, 2);
        var right = Shape.of(2, 3);
        var scalar = Shape.scalar();
        // A = [[1.5,-.5],[2,.5]], az = [.5,-1], B = [[.5,-1,2],[1.5,.5,1]], bz = [-.5,.5,1].
        // Centered A @ B = [[-1,-1.5,1],[6,-4.5,3]]. Applying the scales and adding .5 gives
        // [[-1.5,-5.5,1.5],[6.5,-8.5,2]] before rounding to the output FP8 format.
        var cases = List.of(
                new Fp8MatMulCase(OnnxTensor.FLOAT8E4M3FN, new int[]{0x3c,0xb0,0x40,0x30}, new int[]{0x30,0xb8},
                        new int[]{0x30,0xb8,0x40,0x3c,0x30,0x38}, new int[]{0xb0,0x30,0x38},
                        new int[]{0xbc,0xcb,0x3c,0x4d,0xd0,0x40}),
                new Fp8MatMulCase(OnnxTensor.FLOAT8E4M3FNUZ, new int[]{0x44,0xb8,0x48,0x38}, new int[]{0x38,0xc0},
                        new int[]{0x38,0xc0,0x48,0x44,0x38,0x40}, new int[]{0xb8,0x38,0x40},
                        new int[]{0xc4,0xd3,0x44,0x55,0xd8,0x48}),
                new Fp8MatMulCase(OnnxTensor.FLOAT8E5M2, new int[]{0x3e,0xb8,0x40,0x38}, new int[]{0x38,0xbc},
                        new int[]{0x38,0xbc,0x40,0x3e,0x38,0x3c}, new int[]{0xb8,0x38,0x3c},
                        new int[]{0xbe,0xc6,0x3e,0x46,0xc8,0x40}),
                new Fp8MatMulCase(OnnxTensor.FLOAT8E5M2FNUZ, new int[]{0x42,0xbc,0x44,0x3c}, new int[]{0x3c,0xc0},
                        new int[]{0x3c,0xc0,0x44,0x42,0x3c,0x40}, new int[]{0xbc,0x3c,0x40},
                        new int[]{0xc2,0xca,0x42,0x4a,0xcc,0x44}));
        var graph = GraphProto.newBuilder().setName("qlinear_fp8_pairs");
        var inputs = new ArrayList<HostValue>();
        for (var c : cases) {
            var suffix = c.format().name();
            var input = c.format().descriptor(left);
            graph.addInput(OnnxExport.valueInfo("a_" + suffix, input))
                    .addInitializer(ints("az_" + suffix, c.format(), Shape.of(2), c.aZero()))
                    .addInitializer(ints("b_" + suffix, c.format(), right, c.b()))
                    .addInitializer(ints("bz_" + suffix, c.format(), Shape.of(3), c.bZero()))
                    .addInitializer(ints("yz_" + suffix, c.format(), scalar, c.aZero()[0]));
            inputs.add(HostValue.copyOf(input, MemorySegment.ofArray(c.a())));
        }
        var scales = List.of(OnnxTensor.FLOAT32, OnnxTensor.FLOAT16, OnnxTensor.BFLOAT16);
        for (var type : scales) {
            graph.addInitializer(matmulScale("as_" + type, type, Shape.of(2), 1, .5f))
                    .addInitializer(matmulScale("bs_" + type, type, Shape.of(3), 1, 2, .5f))
                    .addInitializer(matmulScale("ys_" + type, type, scalar, .5f));
        }
        var results = new ArrayList<Fp8MatMulCase>();
        for (int a = 0; a < cases.size(); a++) {
            for (int b = 0; b < cases.size(); b++) {
                var aFormat = cases.get(a).format();
                var bFormat = cases.get(b).format();
                var result = cases.get((a + b) % cases.size());
                var scaleType = scales.get((a + b) % scales.size());
                var y = "y_" + a + "_" + b;
                graph.addNode(node("QLinearMatMul", y, "a_" + aFormat, "as_" + scaleType, "az_" + aFormat,
                                "b_" + bFormat, "bs_" + scaleType, "bz_" + bFormat, "ys_" + scaleType, "yz_" + result.format()))
                        .addOutput(OnnxExport.valueInfo(y, result.format().descriptor(right)));
                results.add(result);
            }
        }
        run(dir, graph, 10, 21, inputs, out -> {
            for (int i = 0; i < results.size(); i++) {
                var result = results.get(i);
                assertEquals(result.format().descriptor(right), out.get(i).descriptor(), "pair " + i);
                assertArrayEquals(result.expected(), out.get(i).toIntArray(), "pair " + i);
            }
        });
    }

    @Test void qLinearMatMulMixedTypesKeepBatchAndVectorGeometry(@TempDir Path dir) throws Exception {
        var scaleType = OnnxTensor.FLOAT16;
        var fp8 = OnnxTensor.FLOAT8E5M2FNUZ;
        var a = OnnxTensor.UINT8.descriptor(Shape.of(2, 2, 2));
        var vector = fp8.descriptor(Shape.of(2));
        var scalar = Shape.scalar();
        var rows = Shape.of(2, 2, 1);
        var columns = Shape.of(3);
        var signed = OnnxTensor.INT8.descriptor(Shape.of(2, 2));
        var unsigned = OnnxTensor.UINT8.descriptor(columns);
        var floatResult = OnnxTensor.FLOAT8E5M2.descriptor(Shape.of(2, 2, 3));
        var graph = GraphProto.newBuilder().setName("qlinear_mixed_geometry")
                .addInput(OnnxExport.valueInfo("a", a)).addInput(OnnxExport.valueInfo("v", vector))
                .addInitializer(ints("b", OnnxTensor.INT8, Shape.of(2, 3), -2, 3, 6, 2, -3, 4))
                .addInitializer(ints("az", OnnxTensor.UINT8, rows, 3, 7, 4, 8))
                .addInitializer(ints("bz", OnnxTensor.INT8, columns, -1, 1, 2))
                .addInitializer(ints("vz", fp8, scalar, 0x3c)) // 0.5
                .addInitializer(ints("iz", OnnxTensor.INT8, scalar, 4))
                .addInitializer(ints("uz", OnnxTensor.UINT8, scalar, 20))
                .addInitializer(ints("fz", OnnxTensor.FLOAT8E5M2, scalar, 0x3c)) // 1
                .addInitializer(matmulScale("as", scaleType, rows, .5f, .25f, 1, 2))
                .addInitializer(matmulScale("bs", scaleType, columns, .5f, 1, 2))
                .addInitializer(matmulScale("half", scaleType, scalar, .5f))
                .addInitializer(matmulScale("unit", scaleType, scalar, 1))
                .addInitializer(matmulScale("two", scaleType, scalar, 2))
                .addNode(node("QLinearMatMul", "signed", "a", "as", "az", "v", "two", "vz", "unit", "iz"))
                .addNode(node("QLinearMatMul", "unsigned", "v", "unit", "vz", "b", "bs", "bz", "half", "uz"))
                .addNode(node("QLinearMatMul", "fp8", "a", "as", "az", "b", "bs", "bz", "unit", "fz"))
                .addOutput(OnnxExport.valueInfo("signed", signed))
                .addOutput(OnnxExport.valueInfo("unsigned", unsigned))
                .addOutput(OnnxExport.valueInfo("fp8", floatResult));
        // The centered vector is [1,-1.5]. Before adding output zero points, the mixed products
        // are [[-4,-1.75],[-7,-12]] and [-5.5,16,4]; the byte pair is multiplied in INT32.
        var inputs = List.of(HostValue.copyOf(a, MemorySegment.ofArray(new int[]{5, 7, 8, 10, 5, 7, 8, 10})),
                HostValue.copyOf(vector, MemorySegment.ofArray(new int[]{0x42, 0xc0})));
        run(dir, graph, 10, 21, inputs, out -> {
            assertEquals(signed, out.get(0).descriptor());
            assertArrayEquals(new int[]{0, 2, -3, -8}, out.get(0).toIntArray());
            assertEquals(unsigned, out.get(1).descriptor());
            assertArrayEquals(new int[]{14, 36, 24}, out.get(1).toIntArray());
            assertEquals(floatResult, out.get(2).descriptor());
            // Byte pair after scales and +1: [[3.5,-5,17],[2,-1.5,6],[5,-9,21],[7,-15,17]].
            assertArrayEquals(new int[]{0x43, 0xc5, 0x4c, 0x40, 0xbe, 0x46, 0x45, 0xc8, 0x4d, 0x47, 0xcc, 0x4c},
                    out.get(2).toIntArray());
        });
    }

    @Test void qLinearMatMulRejectsMixedScaleTypesAndMismatchedZeroPointTypes(@TempDir Path dir) throws Exception {
        var fp8 = OnnxTensor.FLOAT8E4M3FN;
        var scalar = Shape.scalar();
        var matrix = fp8.descriptor(Shape.of(1, 1));
        var graph = GraphProto.newBuilder().setName("invalid_qlinear_types")
                .addInput(OnnxExport.valueInfo("x", matrix))
                .addInitializer(matmulScale("single", OnnxTensor.FLOAT32, scalar, 1))
                .addInitializer(matmulScale("half", OnnxTensor.FLOAT16, scalar, 1))
                .addInitializer(ints("z", fp8, scalar, 0))
                .addInitializer(ints("other", OnnxTensor.FLOAT8E4M3FNUZ, scalar, 0))
                .addOutput(OnnxExport.valueInfo("y", matrix));
        var scales = graph.clone().addNode(node("QLinearMatMul", "y", "x", "half", "z", "x", "single", "z", "single", "z"));
        var badScales = writeModel(dir, scales, 10, 21);
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(badScales)).getMessage().contains("scales must have the same dtype"));
        var zero = graph.addNode(node("QLinearMatMul", "y", "x", "single", "other", "x", "single", "z", "single", "z"));
        var badZero = writeModel(dir, zero, 10, 21);
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(badZero)).getMessage().contains("zero point must match"));
    }

    private record Fp8MatMulCase(OnnxTensor format, int[] a, int[] aZero, int[] b, int[] bZero, int[] expected) {}

    private static TensorProto.Builder matmulScale(String name, OnnxTensor type, Shape shape, float... values) {
        var initializer = tensor(name, type, shape);
        for (float value : values) {
            switch (type) {
                case FLOAT32 -> initializer.addFloatData(value);
                case FLOAT16 -> initializer.addInt32Data(Short.toUnsignedInt(Float.floatToFloat16(value)));
                case BFLOAT16 -> initializer.addInt32Data(Float.floatToRawIntBits(value) >>> 16);
                default -> throw new AssertionError(type);
            }
        }
        return initializer;
    }

    @Test void logicalBitCastPreservesFp8AndFloat16Payloads(@TempDir Path dir) throws Exception {
        var shape = Shape.of(5);
        var fp8 = OnnxTensor.FLOAT8E5M2.descriptor(shape);
        var half = OnnxTensor.FLOAT16.descriptor(shape);
        var graph = GraphProto.newBuilder().setName("raw_floating_codes")
                .addInput(OnnxExport.valueInfo("fp8", fp8)).addInput(OnnxExport.valueInfo("half", half))
                .addNode(node("BitCast", "u8", "fp8").addAttribute(integer("to", OnnxTensor.UINT8.number)))
                .addNode(node("BitCast", "fnuz", "u8").addAttribute(integer("to", OnnxTensor.FLOAT8E4M3FNUZ.number)))
                .addNode(node("BitCast", "u16", "half").addAttribute(integer("to", OnnxTensor.UINT16.number)))
                .addNode(node("BitCast", "restored", "u16").addAttribute(integer("to", OnnxTensor.FLOAT16.number)))
                .addOutput(OnnxExport.valueInfo("u8", OnnxTensor.UINT8.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("fnuz", OnnxTensor.FLOAT8E4M3FNUZ.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("u16", OnnxTensor.UINT16.descriptor(shape)))
                .addOutput(OnnxExport.valueInfo("restored", half));
        int[] codes = {0, 128, 125, 254, 255};
        short[] lanes = {0, (short) 0x8000, 0x7d12, (short) 0xfe0a, 1};
        var halfValue = HostValue.copyOf(half, MemorySegment.ofArray(lanes));
        run(dir, graph, 13, 26, List.of(HostValue.copyOf(fp8, MemorySegment.ofArray(codes)), halfValue), out -> {
            assertArrayEquals(codes, out.get(0).toIntArray());
            assertArrayEquals(codes, out.get(1).toIntArray());
            assertArrayEquals(new int[]{0, 0x8000, 0x7d12, 0xfe0a, 1}, out.get(2).toIntArray());
            assertArrayEquals(halfValue.toByteArray(), out.getLast().toByteArray());
        });
    }

    @Test void exportsSixBitReinterpretationInBothDirectionsForEveryCode(@TempDir Path dir) throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("lanes"));
        var a = new TensorDescriptor(EncodedDataType.FLOAT6E2M3, Shape.scalar());
        var b = new TensorDescriptor(EncodedDataType.FLOAT6E3M2, Shape.scalar());
        var x = Tensor.input(a.withShape(shape));
        var y = Tensor.input(b.withShape(shape));
        var toB = new TensorProducer(new IndexOperation.LogicalBitCast(a, b), List.of(x)).output(0);
        var toA = new TensorProducer(new IndexOperation.LogicalBitCast(b, a), List.of(y)).output(0);
        var identity = new TensorProducer(new IndexOperation.LogicalBitCast(a, a), List.of(x)).output(0);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(toB, toA, identity)).withInputs(List.of(x, y)),
                schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("x", "y"), List.of("to_e3m2", "to_e2m3", "unchanged")), StateSnapshot.of(schema, Map.of()));
        var saved = dir.resolve("six-bit-reinterpretation.synmodel");
        Artifacts.save(saved, artifact);
        var cold = Artifacts.loadCurrent(saved);
        var wire = dir.resolve("six-bit-reinterpretation.onnx");
        Onnx.write(wire, cold);
        var variants = List.of(cold, Onnx.read(wire));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : variants) try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                for (var count : new int[]{64, 0}) {
                    var ascending = IntStream.range(0, count).toArray();
                    var descending = IntStream.range(0, count).map(i -> 63 - i).toArray();
                    var size = Shape.of(count);
                    var out = session.run(List.of(HostValue.copyOf(a.withShape(size), MemorySegment.ofArray(ascending)),
                            HostValue.copyOf(b.withShape(size), MemorySegment.ofArray(descending))));
                    assertEquals(List.of(b.withShape(size), a.withShape(size), a.withShape(size)),
                            out.stream().map(HostValue::descriptor).toList(), backend);
                    assertArrayEquals(ascending, out.get(0).toIntArray(), backend);
                    assertArrayEquals(descending, out.get(1).toIntArray(), backend);
                    assertArrayEquals(ascending, out.get(2).toIntArray(), backend);
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-fp6-reinterpretation");
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }
}
