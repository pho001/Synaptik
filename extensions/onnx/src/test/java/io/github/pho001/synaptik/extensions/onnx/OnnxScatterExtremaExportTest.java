package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.stream.LongStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class OnnxScatterExtremaExportTest {
    @TempDir Path directory;

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT8_E4M3", "FLOAT8_E5M2", "FLOAT16", "BFLOAT16", "FLOAT32", "FLOAT64"})
    void extremaUseStoredOrderAndOnlyCanonicalizeWrittenNaNs(DataType type) throws Exception {
        var updatesShape = Shape.ofDimensions(new DynamicDimension("updates"));
        var data = Tensor.input(portType(type, Shape.of(6)));
        var coordinates = Tensor.input(DataType.INT32, updatesShape);
        var updates = Tensor.input(portType(type, updatesShape));
        var primal = data;
        var patch = updates;
        // Exercise physical FP8 inside the graph without requiring an FP8 public runtime buffer.
        if (type.bitWidth() == 8) {
            var floating = new TensorDescriptor(type, Shape.scalar());
            primal = bitCast(data, floating);
            patch = bitCast(updates, floating);
        }
        var maximum = primal.scatterElements(coordinates, patch, -1, ScatterReduction.MAX);
        var minimum = primal.scatterNd(coordinates.expandDims(-1), patch, ScatterReduction.MIN);
        if (type.bitWidth() == 8) {
            maximum = bitCast(maximum, data.descriptor());
            minimum = bitCast(minimum, data.descriptor());
        }
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(maximum, minimum))
                .withInputs(List.of(data, coordinates, updates)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "indices", "updates"), List.of("maximum", "minimum"));
        var file = directory.resolve("extrema.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("extrema.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);

        int width = type.bitWidth();
        long sign = 1L << (width - 1);
        long lower = sign - 1;
        long allBits = sign | lower;
        long cutoff = type.floatingOrderedMagnitudeLimit();
        long untouched = sign | cutoff | (width == 8 ? 3 : 13);
        long maximumNaN = width <= 16 ? allBits : lower;
        long minimumNaN = width <= 16 ? lower : allBits;
        var base = words(type, sign, 0, 1, sign | 1, cutoff | (width == 8 ? 1 : 7), untouched);
        var expectedMax = words(type, 0, 0, 1, maximumNaN, maximumNaN, untouched);
        var expectedMin = words(type, sign, sign, sign, minimumNaN, minimumNaN, untouched);
        var args = List.of(base, HostValue.ints(Shape.of(6), 0, 1, 2, 3, 4, 0),
                words(type, 0, sign, sign, cutoff | (width == 8 ? 3 : 11), 0, 0));
        var noUpdates = List.of(base, HostValue.ints(Shape.of(0)), words(type));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(nativeModel, imported)) {
                var where = provider + (model == nativeModel ? " native " : " ONNX ") + type;
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    var actual = session.run(args);
                    assertArrayEquals(expectedMax.toByteArray(), actual.getFirst().toByteArray(), where + " MAX");
                    assertArrayEquals(expectedMin.toByteArray(), actual.getLast().toByteArray(), where + " MIN");
                    for (var unchanged : session.run(noUpdates)) assertArrayEquals(base.toByteArray(), unchanged.toByteArray(), where);
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-exact-scatter-extrema-" + type.name().toLowerCase(Locale.ROOT).replace('_', '-'));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT16", "BFLOAT16"})
    void sharesCotangentsUsingTheExactNumberOfTiedWinners(DataType type) throws Exception {
        boolean half = type == DataType.FLOAT16;
        int ties = half ? 2048 : 256;
        var baseShape = Shape.of(3);
        var patchShape = Shape.of(ties + 1);
        var data = Tensor.input(type, baseShape);
        var indices = Tensor.input(DataType.INT32, patchShape);
        var updates = Tensor.input(type, patchShape);
        var seed = Tensor.input(type, baseShape);
        var maximum = data.scatterElements(indices, updates, 0, ScatterReduction.MAX);
        var gradients = Autograd.vjp(maximum, seed);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(gradients.get(data), gradients.get(updates)))
                .withInputs(List.of(data, indices, updates, seed)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "indices", "updates", "seed"), List.of("d_data", "d_updates"));
        var path = directory.resolve("scatter-vjp.synmodel");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(path);
        var wire = directory.resolve("scatter-vjp.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);

        int one = half ? 0x3c00 : 0x3f80;
        int two = 0x4000;
        int shared = half ? 0x0fff : 0x3b7f;
        int[] positions = new int[ties + 1];
        positions[ties] = 1;
        var updatesBits = new long[ties + 1];
        Arrays.fill(updatesBits, one);
        var patchGradient = new long[ties + 1];
        Arrays.fill(patchGradient, 0, ties, shared);
        var args = List.of(words(type, one, two, one), HostValue.ints(patchShape, positions),
                words(type, updatesBits), words(type, one, two, two));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).compileInference()) {
                var result = session.run(args);
                assertArrayEquals(words(type, shared, two, two).toByteArray(), result.getFirst().toByteArray(), provider);
                assertArrayEquals(words(type, patchGradient).toByteArray(), result.getLast().toByteArray(), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-scatter-extrema-vjp-" + type.name().toLowerCase(Locale.ROOT));
    }

    private static Tensor bitCast(Tensor value, TensorDescriptor target) {
        return new TensorProducer(new IndexOperation.LogicalBitCast(value.descriptor().withShape(Shape.scalar()),
                target.withShape(Shape.scalar())), List.of(value)).output(0);
    }

    private static TensorDescriptor portType(DataType type, Shape shape) {
        return type.bitWidth() == 8 ? new TensorDescriptor(NarrowInteger.INT8, shape) : new TensorDescriptor(type, shape);
    }

    private static HostValue words(DataType type, long... lanes) {
        var memory = switch (type.bitWidth()) {
            case 8 -> MemorySegment.ofArray(LongStream.of(lanes).mapToInt(bits -> (byte) bits).toArray());
            case 16 -> {
                var shorts = new short[lanes.length];
                for (int i = 0; i < lanes.length; i++) shorts[i] = (short) lanes[i];
                yield MemorySegment.ofArray(shorts);
            }
            case 32 -> MemorySegment.ofArray(LongStream.of(lanes).mapToInt(bits -> (int) bits).toArray());
            case 64 -> MemorySegment.ofArray(lanes);
            default -> throw new AssertionError(type);
        };
        return HostValue.copyOf(portType(type, Shape.of(lanes.length)), memory);
    }
}
